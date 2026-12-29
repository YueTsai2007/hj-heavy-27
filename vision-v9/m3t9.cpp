#include <m3t/region_modality.h>
#include <opencv2/videoio.hpp>
#include <chrono>
#include <iomanip>
using namespace m3t;
using Pose=Transform3fA;
struct Video: ColorCamera{
 Video(int w,int h):ColorCamera("input"){intrinsics_={w*.75f,w*.75f,w*.5f,h*.5f,w,h};}
 bool SetUp() override{return set_up_=true;}
 bool UpdateImage(bool) override{return !image_.empty();}
 void set(cv::Mat im){image_=im;}
};
void require(bool ok){if(!ok)throw std::runtime_error("M3T stage failed");}
int main(int argc,char** argv){
 if(argc!=5)return 2;
 const bool free_run=std::string(argv[4])=="free";
 const bool single=std::string(argv[4])=="single";
 const bool damped=!free_run;
 cv::setNumThreads(1);
 auto obj=std::make_shared<Body>("inlays","inlays.obj",1.f,true,false,Pose::Identity());
 require(obj->SetUp());
 auto model=std::make_shared<RegionModel>("sparse",obj,"inlays.bin",.85f,2,240,.01f,.002f,false,480);
 require(model->SetUp());
 cv::VideoCapture cap(argv[1]);require(cap.isOpened());
 auto cam=std::make_shared<Video>(cap.get(3),cap.get(4));require(cam->SetUp());
 RegionModality reg("rgb",obj,cam,model);
 reg.set_n_lines_max(180);reg.set_min_continuous_distance(1.5f);
 reg.set_scales({2,1,1});reg.set_standard_deviations({4,2,1.5f});
 reg.set_max_considered_line_length(6.f);reg.set_unconsidered_line_length(.7f);
 require(reg.SetUp());
 std::ifstream input(argv[2]);std::ofstream out(argv[3]);
 require(input.good()&&out.good());
 out<<std::setprecision(9)<<"frame,track,age,ms,rx,ry,rz,tx,ty,tz\n";
 int i,tag,valid,age=-1,total=0;
 while(input>>i>>tag>>valid){
  require(i==total++); Eigen::Vector3f r,t;
  require(bool(input>>r.x()>>r.y()>>r.z()>>t.x()>>t.y()>>t.z()));
  require(cap.grab());
  if(!valid && (free_run||age<0||age>=4)){age=-1;continue;}
  cv::Mat im;require(cap.retrieve(im));cam->set(im);
  auto start=std::chrono::steady_clock::now();
  Pose z=Pose::Identity();z.translation()=t*.001f;
  if(r.norm()>1e-7)z.linear()=Eigen::AngleAxisf(r.norm(),r.normalized()).toRotationMatrix();
  // First observation initializes colour. Subsequent observations are hidden
  // from M3T for three frames to test autonomous tracking.
  if(age<0||(free_run&&age>=3)){
   age=0;obj->set_body2world_pose(z);require(reg.StartModality(i,0));
  }else{
   if(!free_run&&valid){
    age=0;obj->set_body2world_pose(z);
    if(single)require(reg.StartModality(i,0));
   }
   age++;
   for(int j=0;j<3;j++){
    require(reg.CalculateCorrespondences(i,j));
    for(int l=0;l<2;l++){
     require(reg.CalculateGradientAndHessian(i,j,l));
     Eigen::Matrix<float,6,6> H=-reg.hessian();
     H.diagonal().head<3>().array()+=(damped?18000.f:1000.f);
     H.diagonal().tail<3>().array()+=(damped?450000.f:30000.f);
     Eigen::Matrix<float,6,1> step=H.ldlt().solve(reg.gradient());
     require(step.allFinite());
     Pose delta=Pose::Identity();Eigen::Vector3f w=step.head<3>();
     if(w.norm()>1e-7)delta.linear()=Eigen::AngleAxisf(w.norm(),w.normalized()).toRotationMatrix();
     delta.translation()=step.tail<3>();obj->set_body2world_pose(obj->body2world_pose()*delta);
    }
   }
   require(reg.CalculateResults(i));
  }
  Pose y=obj->body2world_pose();
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  Eigen::AngleAxisf aa(y.linear());r=aa.axis()*aa.angle();t=y.translation()*1000;
  out<<i<<','<<tag<<','<<age<<','<<ms;
  for(int j=0;j<3;j++)out<<','<<r[j];
  for(int j=0;j<3;j++)out<<','<<t[j];
  out<<'\n';
 }
 require(total==int(cap.get(7)));
}
