#include "window.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>

static void test(const v5::Station& model) {
    v5::Camera c{{800,0,320,0,800,240,0,0,1},{}};
    v5::Window window(model,c);
    v5::Pose truth{{0,0,600},{3.13,.01,.02},0},seed=truth;
    seed.t[0]+=1.;
    cv::Mat gray=cv::Mat::zeros(480,640,CV_8U);
    for (auto& poly:model.contours(c,truth)) {
        std::vector<cv::Point> v;
        for (auto p:poly) v.emplace_back(p*16);
        cv::fillConvexPoly(gray,v,210,cv::LINE_AA,4);
    }
    for (int i=0;i<7;++i) {
        auto r=window.step(gray,seed,1);
        CV_Assert(r.refined && r.slots==5 && r.frames==std::min(5,i+1));
        CV_Assert(cv::norm(model.project(c,r.pose),model.project(c,truth))<
                  cv::norm(model.project(c,seed),model.project(c,truth)));
    }
    auto blank=window.step(cv::Mat::zeros(gray.size(),gray.type()),seed);
    CV_Assert(!blank.refined && blank.pose.t==seed.t && window.step(gray,seed).frames==1);
    window.reset();
    CV_Assert(window.step(gray,seed).frames==1);
}

int main(int argc,char** argv) try {
    if (argc<3 || argc>4) throw std::runtime_error("v5_window geometry.json video.mp4 [--hold]");
    cv::setNumThreads(1);
    v5::Station model(argv[1]);
    if (std::string(argv[2])=="--self-test") { test(model); return 0; }
    bool hold=argc==4;
    if (hold && std::string(argv[3])!="--hold") throw std::runtime_error("Unknown option");
    cv::VideoCapture cap(argv[2]);
    if (!cap.isOpened()) throw std::runtime_error("Video open failed");
    v5::Camera c{cv::Matx33d::eye(),{}};
    if (!(std::cin>>c.K(0,0)>>c.K(1,1)>>c.K(0,2)>>c.K(1,2))) throw std::runtime_error("Invalid camera");
    for (double& d:c.distortion.val) if (!(std::cin>>d)) throw std::runtime_error("Invalid distortion");
    std::string line;
    std::getline(std::cin,line);
    std::optional<v5::Pose> prev;
    v5::Window win(model,c);
    int last=-1;
    std::cout<<std::setprecision(15);
    while (std::getline(std::cin,line)) {
        std::istringstream in(line);
        int i;
        if (!(in>>i) || i<=last) throw std::runtime_error("Invalid frame");
        if (i!=last+1) { win.reset(); prev.reset(); }
        while (last<i) {
            if (!cap.grab()) throw std::runtime_error("Video ended early");
            ++last;
        }
        std::cout<<i;
        v5::Pixels points(7);
        bool valid=true;
        for (auto& p:points) if (!(in>>p.x>>p.y)) valid=false;
        if (!valid) { prev.reset(); win.reset(); std::cout<<'\n'; continue; }
        cv::Mat image,gray;
        if (!cap.retrieve(image)) throw std::runtime_error("Frame decode failed");
        auto start=std::chrono::steady_clock::now();
        auto seed=model.solve(c,points,prev);
        if (!seed) { prev.reset(); win.reset(); std::cout<<'\n'; continue; }
        prev=seed;
        cv::cvtColor(image,gray,cv::COLOR_BGR2GRAY);
        auto out=win.step(gray,*seed,hold?i%6+1:0);
        auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        std::cout<<' '<<us<<' '<<out.frames<<' '<<out.slots<<' '<<out.samples<<' '<<out.tracks;
        for (auto& p:{*seed,out.pose}) {
            for (double x:p.t.val) std::cout<<' '<<x;
            for (double x:p.r.val) std::cout<<' '<<x;
        }
        std::cout<<'\n';
    }
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
