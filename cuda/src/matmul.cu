#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Each invocation handles one matrix shape. Output files contain raw, measured samples.
#define CHECK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess) throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(e_)); } while(0)
using Clock = std::chrono::steady_clock;

__global__ void naive(const float* a,const float* b,float* c,int m,int n,int k) {
    int row=blockIdx.y*blockDim.y+threadIdx.y, col=blockIdx.x*blockDim.x+threadIdx.x;
    if(row<m && col<n) { float s=0; for(int x=0;x<k;x++) s+=a[size_t(row)*k+x]*b[size_t(x)*n+col]; c[size_t(row)*n+col]=s; }
}
template<int T> __global__ void tiled(const float* a,const float* b,float* c,int m,int n,int k) {
    __shared__ float aa[T][T],bb[T][T];
    int row=blockIdx.y*T+threadIdx.y,col=blockIdx.x*T+threadIdx.x; float s=0;
    for(int base=0;base<k;base+=T) {
        int x=base+threadIdx.x,y=base+threadIdx.y;
        aa[threadIdx.y][threadIdx.x]=(row<m && x<k)?a[size_t(row)*k+x]:0;
        bb[threadIdx.y][threadIdx.x]=(y<k && col<n)?b[size_t(y)*n+col]:0;
        __syncthreads();
        for(int i=0;i<T;i++) s+=aa[threadIdx.y][i]*bb[i][threadIdx.x];
        __syncthreads();
    }
    if(row<m && col<n) c[size_t(row)*n+col]=s;
}
struct Device { float *p=nullptr; explicit Device(size_t n){CHECK(cudaMalloc(&p,n*sizeof(float)));} ~Device(){if(p) cudaFree(p);} };
struct Host { float *p=nullptr; bool pinned; explicit Host(size_t n,bool pin):pinned(pin){if(pin) CHECK(cudaMallocHost(&p,n*sizeof(float))); else {p=new float[n];}} ~Host(){if(pinned) cudaFreeHost(p); else delete[] p;} };
struct Stream { cudaStream_t s{}; Stream(){CHECK(cudaStreamCreate(&s));} ~Stream(){cudaStreamDestroy(s);} };
struct Events { cudaEvent_t e[4]{}; Events(){try {for(auto &x:e) CHECK(cudaEventCreate(&x));} catch(...) {for(auto x:e) if(x) cudaEventDestroy(x); throw;}} ~Events(){for(auto x:e) if(x) cudaEventDestroy(x);} };
struct Sample { std::string method, memory; int iteration; float h2d,kernel,d2h; double wall,gflops,h2d_gbps,d2h_gbps,speedup,error; };

void launch(int tile,bool is_tiled,dim3 grid,dim3 block,cudaStream_t s,const float* a,const float* b,float* c,int m,int n,int k) {
    if(!is_tiled) naive<<<grid,block,0,s>>>(a,b,c,m,n,k);
    else if(tile==8) tiled<8><<<grid,block,0,s>>>(a,b,c,m,n,k);
    else if(tile==16) tiled<16><<<grid,block,0,s>>>(a,b,c,m,n,k);
    else tiled<32><<<grid,block,0,s>>>(a,b,c,m,n,k);
    CHECK(cudaGetLastError());
}
void write_results(const std::vector<Sample>& samples,int m,int n,int k,int tile,double cpu,const std::string& json,const std::string& csv) {
    if(!csv.empty()) {
        std::ofstream out(csv); if(!out) throw std::runtime_error("cannot open CSV");
        out << "m,n,k,tile,method,memory,iteration,cpu_ms,h2d_ms,kernel_ms,d2h_ms,end_to_end_ms,gflops,h2d_gbps,d2h_gbps,cpu_kernel_speedup,max_abs_error\n";
        for(auto &s:samples) out<<m<<','<<n<<','<<k<<','<<tile<<','<<s.method<<','<<s.memory<<','<<s.iteration<<','<<cpu<<','<<s.h2d<<','<<s.kernel<<','<<s.d2h<<','<<s.wall<<','<<s.gflops<<','<<s.h2d_gbps<<','<<s.d2h_gbps<<','<<s.speedup<<','<<s.error<<'\n';
    }
    if(!json.empty()) {
        std::ofstream out(json); if(!out) throw std::runtime_error("cannot open JSON");
        out<<"{\"origin\":\"measured\",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"tile\":"<<tile<<",\"cpu_ms\":"<<cpu<<",\"samples\":[";
        for(size_t i=0;i<samples.size();i++) {auto &s=samples[i]; if(i)out<<','; out<<"{\"method\":\""<<s.method<<"\",\"memory\":\""<<s.memory<<"\",\"iteration\":"<<s.iteration<<",\"h2d_ms\":"<<s.h2d<<",\"kernel_ms\":"<<s.kernel<<",\"d2h_ms\":"<<s.d2h<<",\"end_to_end_ms\":"<<s.wall<<",\"gflops\":"<<s.gflops<<",\"h2d_gbps\":"<<s.h2d_gbps<<",\"d2h_gbps\":"<<s.d2h_gbps<<",\"cpu_kernel_speedup\":"<<s.speedup<<",\"max_abs_error\":"<<s.error<<'}'; }
        out<<"]}\n";
    }
}
int main(int argc,char** argv) {
 try {
    int m=127,n=131,k=129,tile=16,warmup=2,iters=10; bool async=false; std::string memory="both",json,csv;
    int i=1;
    if(argc>=4 && argv[1][0]!='-') {m=std::stoi(argv[1]); n=std::stoi(argv[2]); k=std::stoi(argv[3]); i=4;}
    for(;i<argc;i++) {std::string x=argv[i]; if(x=="--async") {async=true; continue;} if(i+1==argc) throw std::runtime_error("missing option value"); std::string v=argv[++i]; if(x=="--tile")tile=std::stoi(v); else if(x=="--warmup")warmup=std::stoi(v); else if(x=="--iterations")iters=std::stoi(v); else if(x=="--memory")memory=v; else if(x=="--json")json=v; else if(x=="--csv")csv=v; else throw std::runtime_error("unknown option: "+x); }
    if(m<1||n<1||k<1||m>8192||n>8192||k>8192||warmup<0||iters<1||(tile!=8&&tile!=16&&tile!=32)||(memory!="both"&&memory!="pageable"&&memory!="pinned")) throw std::runtime_error("invalid dimensions/options; tile 8,16,32; memory both,pageable,pinned; max dimension 8192");
    if(async && memory!="pinned") throw std::runtime_error("--async requires --memory pinned");
    cudaDeviceProp prop; int dev; CHECK(cudaGetDevice(&dev)); CHECK(cudaGetDeviceProperties(&prop,dev));
    if(tile*tile>prop.maxThreadsPerBlock) throw std::runtime_error("tile exceeds device thread limit");
    size_t na=size_t(m)*k,nb=size_t(k)*n,nc=size_t(m)*n;
    std::vector<float> ref(nc,0), a(na), b(nb); for(size_t j=0;j<na;j++)a[j]=float(int(j%13)-6)/13; for(size_t j=0;j<nb;j++)b[j]=float(int(j%11)-5)/11;
    auto start=Clock::now(); for(int row=0;row<m;row++) for(int col=0;col<n;col++) for(int x=0;x<k;x++)ref[size_t(row)*n+col]+=a[size_t(row)*k+x]*b[size_t(x)*n+col];
    double cpu=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    Device da(na),db(nb),dc(nc); Stream stream; Events ev; std::vector<Sample> samples;
    for(bool pinned:{false,true}) {
      if((memory=="pageable"&&pinned)||(memory=="pinned"&&!pinned)) continue;
      Host ha(na,pinned),hb(nb,pinned),hc(nc,pinned); std::copy(a.begin(),a.end(),ha.p); std::copy(b.begin(),b.end(),hb.p);
      for(bool use_tiled:{false,true}) for(int rep=-warmup;rep<iters;rep++) {
        auto wall=Clock::now();
        CHECK(cudaEventRecord(ev.e[0],stream.s));
        // Pageable copies are deliberately synchronous; pinned --async uses an explicit stream.
        if(async) { CHECK(cudaMemcpyAsync(da.p,ha.p,na*sizeof(float),cudaMemcpyHostToDevice,stream.s)); CHECK(cudaMemcpyAsync(db.p,hb.p,nb*sizeof(float),cudaMemcpyHostToDevice,stream.s)); }
        else { CHECK(cudaStreamSynchronize(stream.s)); CHECK(cudaMemcpy(da.p,ha.p,na*sizeof(float),cudaMemcpyHostToDevice)); CHECK(cudaMemcpy(db.p,hb.p,nb*sizeof(float),cudaMemcpyHostToDevice)); }
        CHECK(cudaEventRecord(ev.e[1],stream.s)); dim3 block(tile,tile),grid((n+tile-1)/tile,(m+tile-1)/tile);
        launch(tile,use_tiled,grid,block,stream.s,da.p,db.p,dc.p,m,n,k); CHECK(cudaEventRecord(ev.e[2],stream.s));
        if(async) CHECK(cudaMemcpyAsync(hc.p,dc.p,nc*sizeof(float),cudaMemcpyDeviceToHost,stream.s));
        else { CHECK(cudaStreamSynchronize(stream.s)); CHECK(cudaMemcpy(hc.p,dc.p,nc*sizeof(float),cudaMemcpyDeviceToHost)); }
        CHECK(cudaEventRecord(ev.e[3],stream.s)); CHECK(cudaEventSynchronize(ev.e[3]));
        double elapsed=std::chrono::duration<double,std::milli>(Clock::now()-wall).count();
        float h2d, kernel,d2h; CHECK(cudaEventElapsedTime(&h2d,ev.e[0],ev.e[1])); CHECK(cudaEventElapsedTime(&kernel,ev.e[1],ev.e[2])); CHECK(cudaEventElapsedTime(&d2h,ev.e[2],ev.e[3]));
        double err=0; for(size_t j=0;j<nc;j++) {double diff=std::abs(double(hc.p[j])-ref[j]); if(!std::isfinite(hc.p[j]) || diff>1e-3+1e-4*std::abs(ref[j])) throw std::runtime_error("CPU verification failed"); err=std::max(err,diff);}
        if(rep>=0) samples.push_back({use_tiled?"tiled":"naive",pinned?"pinned":"pageable",rep,h2d,kernel,d2h,elapsed,kernel>0?2.0*m*n*k/(kernel*1e6):0,h2d>0?(na+nb)*sizeof(float)/(h2d*1e6):0,d2h>0?nc*sizeof(float)/(d2h*1e6):0,kernel>0?cpu/kernel:0,err});
      }
    }
    write_results(samples,m,n,k,tile,cpu,json,csv);
    std::cout<<"verified "<<samples.size()<<" samples on "<<prop.name<<"; CPU reference ms="<<cpu<<"\n";
    if(async) std::cout<<"Async copies use one ordered stream; overlap is not implied.\n";
    return 0;
 } catch(const std::exception& e) {std::cerr<<"error: "<<e.what()<<'\n'; return 1;}
}
