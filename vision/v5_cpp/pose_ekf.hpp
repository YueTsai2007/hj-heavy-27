#pragma once
#include "station.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace v5 {
// Left-error EKF in camera coordinates. Position chart (fx X/Z, fy Y/Z,
// log Z) decouples angular jitter from noisy monocular range. Units per
// decoded frame; call reset() after a discontinuity or camera change.
class PoseEKF {
    using M3 = cv::Matx33d;
    using V = cv::Vec3d;
    M3 R = M3::eye();
    V p{}, v{}, w{};
    cv::Mat P;
    double maneuver = 1;

    static M3 expR(V r) {
        M3 a;
        cv::Rodrigues(r, a);
        return a;
    }
    static V logR(M3 a) {
        V r;
        cv::Rodrigues(a, r);
        return r;
    }
    static M3 leftJ(V r) {
        M3 a(0,-r[2],r[1], r[2],0,-r[0], -r[1],r[0],0);
        double t = cv::norm(r);
        if (t < 1e-5) return M3::eye() + a*.5 + (a*a)*(1./6);
        return M3::eye() + a*((1-std::cos(t))/(t*t))
                         + (a*a)*((t-std::sin(t))/(t*t*t));
    }
    static void block(cv::Mat& a, int row, int col, const M3& b) {
        cv::Mat(b).copyTo(a(cv::Rect(col,row,3,3)));
    }

public:
    void reset() { *this = PoseEKF{}; }

    Pose step(const Pose& m, const Camera& c, bool approximate, int slots, double score,
              std::optional<cv::Point2d> flow = {}) {
        const double fx=c.K(0,0), fy=c.K(1,1), z=m.t[2];
        if (!(z>0) || !std::isfinite(m.t.dot(m.t)+m.r.dot(m.r)+score))
            throw std::invalid_argument("EKF requires a finite positive-depth observation");
        const V y(fx*m.t[0]/z, fy*m.t[1]/z, std::log(z));
        const M3 B=expR(m.r);
        const double evidence = 1 + .22*std::max(0,4-slots) + (1-std::clamp(score,0.,1.));
        const double scale = std::clamp(z/fx,.5,2.);
        const double pixel = approximate ? 2.5 : .85;
        const double depth = approximate ? .035 : .003;
        const double angle = approximate ? .08 : .021;
        const double noise[] = {pixel,pixel,depth*scale,angle*scale,angle*scale,angle*.4};
        const double accel[] = {1,1,.004,.012,.012,.009};
        cv::Mat N=cv::Mat::zeros(6,6,CV_64F);
        for (int i=0;i<6;++i) N.at<double>(i,i)=std::pow(noise[i]*evidence,2);
        if (P.empty()) {
            p=y;
            R=B;
            P=cv::Mat::zeros(12,12,CV_64F);
            N.copyTo(P(cv::Rect(0,0,6,6)));
            for (int i=0;i<6;++i) P.at<double>(i+6,i+6)=std::pow(16*accel[i],2);
            return m;
        }

        // In the zero-distortion approximate camera, use inlier-supported
        // flow as a noisy control. Do not count it as an independent pose.
        const bool control=approximate && flow &&
            std::hypot(y[0]-p[0]-flow->x,y[1]-p[1]-flow->y)<10.;
        // Retain a small velocity contribution to suppress flow jitter.
        const double mix=control && std::hypot(flow->x-v[0],flow->y-v[1])<6 ? .70 : 1.;
        if (control) {
            v[0]+=mix*(flow->x-v[0]);
            v[1]+=mix*(flow->y-v[1]);
        }
        const M3 D=expR(w);
        const V dp=y-(p+v), dr=logR(B*(D*R).t());
        if (cv::norm(dp)>65 || std::abs(dp[2])>.35 || cv::norm(dr)>1.2) {
            reset();
            return step(m,c,approximate,slots,score);
        }
        cv::Mat F=cv::Mat::eye(12,12,CV_64F);
        block(F,0,6,M3::eye());
        block(F,3,3,D);
        block(F,3,9,leftJ(w));
        cv::Mat G=cv::Mat::zeros(12,6,CV_64F);
        block(G,0,0,M3::eye()*.5);
        block(G,3,3,leftJ(w)*.5);
        block(G,6,0,M3::eye());
        block(G,9,3,M3::eye());
        for (int i=0;i<6;++i) G.col(i) *= accel[i]*maneuver;
        if (control) {
            for (int i=0;i<2;++i) {
                F.at<double>(i,i+6)=1-mix;
                F.at<double>(i+6,i+6)=1-mix;
                G.at<double>(i,i)=G.at<double>(i+6,i)=1.1*mix;
            }
        }
        // With no usable flow, allow an unmodelled camera acceleration.
        if (approximate && !control) {
            for (int i=0;i<2;++i) {
                G.at<double>(i,i)=std::clamp(std::abs(dp[i]),3.,30.);
                G.at<double>(i+6,i)=1.;
            }
        }
        P=F*P*F.t()+G*G.t();
        cv::Mat residual=(cv::Mat_<double>(6,1)<<dp[0],dp[1],dp[2],dr[0],dr[1],dr[2]);
        // Blockwise normalized innovation: a range spike must not suppress
        // a reliable horizontal update. Adapt next frame's process noise slowly.
        const cv::Rect top(0,0,6,6);
        cv::Mat S=P(top)+N;
        double activity=0;
        for (int i=0;i<6;) {
            const int n=i==0 ? 2 : i==2 ? 1 : 3;
            const auto e=residual.rowRange(i,i+n);
            double nis=e.dot(S(cv::Rect(i,i,n,n)).inv(cv::DECOMP_CHOLESKY)*e)/n;
            if (i==0) activity=nis;
            N(cv::Rect(i,i,n,n)) *= std::clamp(nis/4.,1.,12.);
            i+=n;
        }
        maneuver=.8*maneuver+.2*std::clamp(std::sqrt(activity),.55,2.5);
        S=P(top)+N;
        cv::Mat K=P.colRange(0,6)*S.inv(cv::DECOMP_CHOLESKY);
        cv::Mat d=K*residual;
        auto delta=[&](int i){ return V(d.at<double>(i),d.at<double>(i+1),d.at<double>(i+2)); };
        p+=v+delta(0);
        R=expR(delta(3))*D*R;
        v+=delta(6);
        w+=delta(9);
        // Joseph covariance update followed by the SO(3) error reset.
        cv::Mat A=cv::Mat::eye(12,12,CV_64F);
        A.colRange(0,6)-=K;
        P=A*P*A.t()+K*N*K.t();
        cv::Mat J=cv::Mat::eye(12,12,CV_64F);
        block(J,3,3,leftJ(delta(3)));
        P=J*P*J.t();
        P=(P+P.t())*.5;
        // Bound the reported correction when motion evidence is unreliable.
        V output=p;
        if (approximate) {
            const double offset=std::hypot(p[0]-y[0],p[1]-y[1]);
            if (offset>2.5)
                for (int i=0;i<2;++i) output[i]=y[i]+(p[i]-y[i])*2.5/offset;
        }
        double range=std::exp(p[2]);
        return {{range*output[0]/fx,range*output[1]/fy,range},logR(R),m.rms};
    }
};
}
