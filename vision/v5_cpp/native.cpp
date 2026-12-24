#include <fstream>
#include "detector.hpp"
#include "window.hpp"
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <algorithm>

using namespace v5;

static cv::Rect crop(cv::Size im,cv::Point2d center,double side) {
    int n=std::clamp(cvRound(side),std::min(76,std::min(im.width,im.height)),std::min(im.width,im.height));
    return {std::clamp(cvRound(center.x-n*.5),0,im.width-n),
            std::clamp(cvRound(center.y-n*.5),0,im.height-n),n,n};
}

// Verify broad light regions on the upper bevel and both flanks. A thin
// broadcast HUD ring can generate many gradients and even high YOLO scores.
static bool contrast(const cv::Mat& image, cv::Point2d center, double span) {
    cv::Mat patch;
    int side=std::max(24,cvRound(span*2));
    cv::getRectSubPix(image,{side,side},center,patch);
    cv::resize(patch,patch,{100,100});
    auto percentile=[&](cv::Rect box,double fraction) {
        std::vector<int> values;
        for (int y=box.y;y<box.br().y;++y) for (int x=box.x;x<box.br().x;++x) {
            auto p=patch.at<cv::Vec3b>(y,x);
            values.push_back(std::max({p[0],p[1],p[2]}));
        }
        auto mid=values.begin()+int(fraction*values.size());
        std::nth_element(values.begin(),mid,values.end());
        return *mid;
    };
    int inside=percentile({36,37,28,26},.45);
    int top=percentile({30,7,40,22},.88);
    int left=percentile({10,18,22,27},.90), right=percentile({68,18,22,27},.90);
    return inside<180 && top-inside>=55 && (left+right)/2-inside>=60;
}

static void test() {
    cv::Mat patch=cv::Mat::zeros(100,100,CV_8UC3);
    cv::circle(patch,{50,50},25,{40,200,210},1);
    CV_Assert(!contrast(patch,{49.5,49.5},50));
    for (int x:{18,50,82}) cv::rectangle(patch,{x-7,x==50?12:27,14,10},{175,175,175},-1);
    CV_Assert(contrast(patch,{49.5,49.5},50));
    float raw[52]{};
    raw[8]=.8f;
    for (int i=0;i<7;++i) {
        raw[10+i*6]=20+2*i;
        raw[12+i*6]=40+4*i;
        raw[14+i*6]=.9f;
    }
    auto v=Detector::decode(raw,2,.4,2,{2,-5});
    CV_Assert(v.size()==1 && v[0].points[6]==cv::Point2d(18,27));
    raw[14]=0;
    CV_Assert(Detector::decode(raw,2,.4,2,{2,-5}).empty());
    CV_Assert(crop({960,448},{940,420},200)==cv::Rect(760,248,200,200));
}

int main(int argc,char** argv) try {
    if (argc==2 && std::string(argv[1])=="--self-test") { test(); return 0; }
    if (argc!=5) throw std::runtime_error("v5_native geometry.json station.onnx video.mp4 camera.txt|--approx");
    cv::setNumThreads(1);
    Station station(argv[1]);
    Detector net(argv[2]);
    cv::VideoCapture cap(argv[3]);
    cv::Mat image,gray;
    if (!cap.read(image)) throw std::runtime_error("Cannot read video");
    const int w=image.cols,h=image.rows;
    const bool approx=std::string(argv[4])=="--approx";
    Camera c{{.9*w,0,.5*w,0,.9*w,.5*h,0,0,1},{}};
    if (!approx) {
        std::ifstream file(argv[4]);
        int width,height;
        if (!(file>>width>>height>>c.K(0,0)>>c.K(1,1)>>c.K(0,2)>>c.K(1,2)) ||
            width!=w || height!=h || c.K(0,0)<=0 || c.K(1,1)<=0)
            throw std::runtime_error("Invalid calibration or image size mismatch");
        for (double& d:c.distortion.val) if (!(file>>d)) throw std::runtime_error("Invalid distortion");
    }
    Window win(station,c);
    std::optional<Pose> prev;
    Pixels prior;
    int frame=0,miss=0,search=0;
    std::cout<<std::setprecision(12);
    do {
        const auto start=std::chrono::steady_clock::now();
        const bool local=!prior.empty();
        const double span=local?cv::norm(prior[3]-prior[0]):0;
        cv::Rect roi;
        if (local) roi=crop(image.size(),prior[6],span*(miss==0?2.9:miss%2?2.1:3.6));
        else {
            // Cover both small distant panels and close approaches without
            // resizing the full panoramic view on every lost frame.
            constexpr double tiles[][3]={
                {.5,.5,.46},{.5,.5,1.},{.26,.48,.46},{.74,.48,.46},
                {.5,.25,.46},{.5,.75,.46},{.30,.5,1.},{.70,.5,1.},
                {.5,.5,.32},{.5,.5,.68},{.5,.5,0.}};
            const auto& t=tiles[search++%11];
            roi=t[2]?crop(image.size(),{w*t[0],h*t[1]},h*t[2]):cv::Rect(0,0,w,h);
        }
        auto hits=net.run(image,roi,local?.28f:.45f);
        auto detected=std::chrono::steady_clock::now();
        std::optional<Result> result;
        double score=0;
        for (auto& hit:hits) {
            const auto& p=hit.points;
            double size=cv::norm(p[3]-p[0]);
            if (size<20 || size>1.5*h || !p[6].inside(cv::Rect2d(0,0,w,h))) continue;
            if (local && (cv::norm(p[6]-prior[6])>.65*span || size<.58*span || size>1.65*span)) continue;
            if (!contrast(image,p[6],size)) continue;
            auto pose=station.solve(c,p,prev);
            if (!pose) continue;
            cv::cvtColor(image,gray,cv::COLOR_BGR2GRAY);
            auto r=win.step(gray,*pose);
            // Near frontal views can flip between planar minima. Retry the
            // last measured orientation at the new center and depth only.
            if ((r.slots<2 || r.samples<14) && prev) {
                win.reset();
                auto alternative=*pose;
                alternative.r=prev->r;
                if (cv::norm(station.project(c,alternative),p)/std::sqrt(7.)<.07*size)
                    r=win.step(gray,alternative);
            }
            if (r.slots<(prev?2:3) || r.samples<14) { win.reset(); continue; }
            score=hit.score;
            result=r;
            prev=r.pose;
            prior=station.project(c,*prev);
            miss=0;
            break;
        }
        if (!result) {
            win.reset();
            prev.reset();
            if (++miss>=6) prior.clear();
        }
        const auto end=std::chrono::steady_clock::now();
        std::cout<<frame++<<' '<<std::chrono::duration<double,std::milli>(end-start).count()
                 <<' '<<std::chrono::duration<double,std::milli>(detected-start).count()
                 <<' '<<approx<<' '<<local<<' '<<hits.size()<<' '<<score;
        if (result) {
            std::cout<<' '<<result->slots<<' '<<result->frames;
            for (double v:prev->t.val) std::cout<<' '<<v;
            for (double v:prev->r.val) std::cout<<' '<<v;
        }
        std::cout<<'\n';
    } while (cap.read(image));
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
