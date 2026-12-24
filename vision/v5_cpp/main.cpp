#include "station.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <chrono>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("geometry self-test failed");
}

int main(int argc,char** argv) try {
    if (argc<2) throw std::runtime_error("v5_pose geometry.json [--self-test]");
    v5::Station model(argv[1]);
    v5::Camera c{{800,0,320,0,805,240,0,0,1},{-.08,.015,.001,0,0}};
    if (argc==3 && std::string(argv[2])=="--self-test") {
        for (double z:{450.,900.,1800.}) for (double angle:{-.35,.05,.45}) {
            v5::Pose p{{20.,-10.,z},{3.04,angle,.25},0};
            auto uv=model.project(c,p);
            auto q=model.solve(c,uv);
            check(q && q->rms<1e-5 && cv::norm(p.t-q->t)<.001);
            auto polys=model.contours(c,*q);
            for (auto& poly:polys) check(poly.size()==18);
            std::swap(uv[1],uv[3]);
            check(!model.solve(c,uv));
        }
        check(!model.solve(c,v5::Pixels(7)));
        std::cout<<"self-test OK\n";
        return 0;
    }
    if (argc!=2 || !(std::cin>>c.K(0,0)>>c.K(1,1)>>c.K(0,2)>>c.K(1,2)))
        throw std::runtime_error("Expected fx fy cx cy");
    for (double& d:c.distortion.val) if (!(std::cin>>d)) throw std::runtime_error("Expected five distortion parameters");
    std::string line;
    std::getline(std::cin,line);
    std::optional<v5::Pose> previous;
    int last=-2;
    std::cout<<std::setprecision(15);
    while (std::getline(std::cin,line)) {
        std::istringstream input(line);
        int frame;
        if (!(input>>frame) || frame<0 || frame<=last) throw std::runtime_error("Invalid frame number");
        if (frame!=last+1) previous.reset();
        last=frame;
        v5::Pixels points(7);
        bool valid=true;
        for (auto& p:points) if (!(input>>p.x>>p.y)) valid=false;
        auto t=std::chrono::steady_clock::now();
        previous=valid?model.solve(c,points,previous):std::nullopt;
        double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
        std::cout<<frame<<' '<<us;
        if (previous) {
            for (auto v:previous->t.val) std::cout<<' '<<v;
            for (auto v:previous->r.val) std::cout<<' '<<v;
            std::cout<<' '<<previous->rms;
            for(auto& poly:model.contours(c,*previous))
                for(auto p:poly) std::cout<<' '<<p.x<<' '<<p.y;
        }
        std::cout<<'\n';
    }
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
