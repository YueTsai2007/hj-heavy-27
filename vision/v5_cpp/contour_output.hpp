#pragma once
#include "station.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace v5 {

// A causal output correction. Never change the ROI/search prior.
class ContourOutput {
    cv::Vec3d translation{}, rotation{};
    double expansion=0;
    bool valid=false;
    std::optional<cv::Point2d> last_center;
    double log_depth=0, rate=0;

    static double median(std::vector<double>& a) {
        std::sort(a.begin(),a.end());
        return .5*(a[a.size()/2]+a[(a.size()-1)/2]);
    }

public:
    // Sample along outward normals on the straight sections of each side.
    // Use a quadratic fit to the three samples around a positive gradient
    // maximum. Each side contributes at most one vote to the scale estimate.
    static std::optional<double> contour(const cv::Mat& gray, const Pixels& q,
                                         const cv::Mat& hud={}) {
        if (q.size()!=7 || gray.empty()) return {};
        const double span=cv::norm(q[3]-q[0]);
        if (!(span>=45 && span<=gray.cols)) return {};
        const double step=std::clamp(span/150.,.6,1.5);
        std::vector<double> sides;
        for (int i=0;i<6;++i) {
            cv::Point2d edge=q[(i+1)%6]-q[i];
            const double length=cv::norm(edge);
            if (length<12) continue;
            const cv::Point2d normal(edge.y/length,-edge.x/length);
            const double radius=normal.dot(q[i]-q[6]);
            if (radius<.2*span) continue;
            std::vector<double> offsets;
            for (int j=0;j<19;++j) {
                auto mid=q[i]+edge*(.18+.64*j/18);
                std::array<double,18> s;
                bool ok=true;
                for (int k=0;k<18;++k) {
                    const auto p=mid+normal*((k-5)*step);
                    if (!(p.x>=0 && p.y>=0 && p.x<gray.cols-1 && p.y<gray.rows-1)) {
                        ok=false;
                        break;
                    }
                    const int x=int(p.x),y=int(p.y);
                    if (!hud.empty() && hud.at<uchar>(y,x)) { ok=false; break; }
                    double u=p.x-x,v=p.y-y;
                    auto a=gray.ptr<uchar>(y)+x, b=gray.ptr<uchar>(y+1)+x;
                    s[k]=(1-v)*((1-u)*a[0]+u*a[1])+v*((1-u)*b[0]+u*b[1]);
                }
                if (!ok) continue;
                auto grad=[&](int k) {return s[k+1]-s[k-1];};
                int k=2;
                for (int h=3;h<=15;++h) if (grad(h)>grad(k)) k=h;
                if (k==2 || k==15 || grad(k)<9) continue;
                double a=grad(k-1), b=grad(k), c=grad(k+1);
                double delta=.5*(c-a)/std::max(1.,2*b-a-c);
                offsets.push_back((k-5+delta)*step/radius);
            }
            if (offsets.size()>=6) sides.push_back(median(offsets));
        }
        if (sides.size()<2) return {};
        return std::clamp(median(sides),-.05,.10);
    }

    void reset() { *this=ContourOutput{}; }

    // Approximate intrinsics only. Keep monocular scale fluctuations out
    // of the bearing estimate. Do not feed this correction back to the crop.
    Pose stabilize(const Camera& c, Pose pose, std::optional<cv::Point2d> flow, int slots) {
        const double z=pose.t[2], fx=c.K(0,0), fy=c.K(1,1);
        cv::Point2d center(fx*pose.t[0]/z,fy*pose.t[1]/z);
        double measured=std::log(z);
        if (last_center && std::abs(measured-log_depth)<.15 && cv::norm(center-*last_center)<60) {
            double prediction=log_depth+rate;
            rate=.90*rate+.12*(measured-prediction);
            log_depth=prediction+.35*(measured-prediction);
            if (flow && slots>=3) {
                auto innovation=*last_center+*flow-center;
                double norm=cv::norm(innovation);
                if (norm<8) center+=innovation*std::min(.5,1.5/std::max(.01,norm));
            }
        } else {
            log_depth=measured;
            rate=0;
        }
        last_center=center;
        pose.t=cv::Vec3d(center.x/fx,center.y/fy,1.)*std::exp(log_depth);
        return pose;
    }

    Pose step(const Station& st,const Camera& camera,const Pose& base,
              const Pose& refined,bool approximate,const cv::Mat& gray,
              const cv::Mat& hud={}) {
        Pose out=refined;
        if (approximate) {
            auto vote=contour(gray,st.project(camera,refined),hud);
            expansion=valid ? .7*expansion+.3*vote.value_or(0.) : vote.value_or(0.);
            valid=true;
            out.t*=1./(1.+expansion);
            return out;
        }

        // Smooth only the M5 correction in the camera tangent space.
        // When the gate closes, decay it instead of dropping it in one frame.
        cv::Matx33d R,B,D;
        cv::Rodrigues(refined.r,R);
        cv::Rodrigues(base.r,B);
        cv::Vec3d dr;
        cv::Rodrigues(R*B.t(),dr);
        const auto dt=refined.t-base.t;
        translation=.35*translation+.65*dt;
        rotation=.25*rotation+.75*dr;
        if (cv::norm(translation)<1e-6 && cv::norm(rotation)<1e-7) return base;
        cv::Rodrigues(rotation,D);
        cv::Rodrigues(D*B,out.r);
        out.t=base.t+translation;
        return out;
    }
};
}
