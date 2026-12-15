#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess) throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(e)); } while(0)
__global__ void matmul(const float* a,const float* b,float* c,int m,int n,int k) {
    int row=blockIdx.y*blockDim.y+threadIdx.y,col=blockIdx.x*blockDim.x+threadIdx.x;
    if(row<m && col<n) {float sum=0; for(int x=0;x<k;++x) sum+=a[size_t(row)*k+x]*b[size_t(x)*n+col]; c[size_t(row)*n+col]=sum;}
}
struct Pinned {float* p=nullptr; explicit Pinned(size_t n){CHECK(cudaMallocHost(&p,n*sizeof(float)));} ~Pinned(){if(p)cudaFreeHost(p);} Pinned(const Pinned&)=delete;};
struct Slot {
    float *a=nullptr,*b=nullptr,*c=nullptr; cudaStream_t stream{}; cudaEvent_t done{}; bool in_flight=false;
    Slot(size_t na,size_t nb,size_t nc) {try {CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)); CHECK(cudaEventCreateWithFlags(&done,cudaEventDisableTiming)); CHECK(cudaMalloc(&a,na*sizeof(float))); CHECK(cudaMalloc(&b,nb*sizeof(float))); CHECK(cudaMalloc(&c,nc*sizeof(float)));} catch(...) {cleanup(); throw;}}
    void cleanup(){if(stream)cudaStreamSynchronize(stream); if(a)cudaFree(a);if(b)cudaFree(b);if(c)cudaFree(c);if(done)cudaEventDestroy(done);if(stream)cudaStreamDestroy(stream); a=b=c=nullptr;done=nullptr;stream=nullptr;}
    ~Slot(){cleanup();} Slot(const Slot&)=delete;
};
double experiment(int m,int n,int k,int rows,int count,const float* a,const float* b,float* c) {
    std::vector<std::unique_ptr<Slot>> slots;
    for(int i=0;i<count;i++) slots.emplace_back(new Slot(size_t(rows)*k,size_t(k)*n,size_t(rows)*n));
    auto start=std::chrono::steady_clock::now();
    int part=0;
    for(int offset=0;offset<m;offset+=rows,++part) {
        Slot& s=*slots[part%count];
        if(s.in_flight) CHECK(cudaEventSynchronize(s.done));
        int height=std::min(rows,m-offset);
        CHECK(cudaMemcpyAsync(s.a,a+size_t(offset)*k,size_t(height)*k*sizeof(float),cudaMemcpyHostToDevice,s.stream));
        CHECK(cudaMemcpyAsync(s.b,b,size_t(k)*n*sizeof(float),cudaMemcpyHostToDevice,s.stream));
        dim3 block(16,16),grid((n+15)/16,(height+15)/16);
        matmul<<<grid,block,0,s.stream>>>(s.a,s.b,s.c,height,n,k); CHECK(cudaGetLastError());
        CHECK(cudaMemcpyAsync(c+size_t(offset)*n,s.c,size_t(height)*n*sizeof(float),cudaMemcpyDeviceToHost,s.stream));
        CHECK(cudaEventRecord(s.done,s.stream)); s.in_flight=true;
    }
    for(auto& s:slots) if(s->in_flight) CHECK(cudaEventSynchronize(s->done));
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}
int main(int argc,char** argv) {
 try {
    int m=argc>1?std::stoi(argv[1]):257,n=argc>2?std::stoi(argv[2]):131,k=argc>3?std::stoi(argv[3]):129;
    int rows=argc>4?std::stoi(argv[4]):32,count=argc>5?std::stoi(argv[5]):4;
    if(m<1||n<1||k<1||rows<1||count<2||count>16||m>8192||n>8192||k>8192||rows>m) throw std::runtime_error("usage: streams [M N K chunk_rows streams(2..16)]");
    Pinned a(size_t(m)*k),b(size_t(k)*n),c(size_t(m)*n);
    for(size_t i=0;i<size_t(m)*k;i++) a.p[i]=float(int(i%13)-6)/13;
    for(size_t i=0;i<size_t(k)*n;i++) b.p[i]=float(int(i%11)-5)/11;
    std::vector<float> ref(size_t(m)*n,0);
    for(int i=0;i<m;i++)for(int j=0;j<n;j++)for(int x=0;x<k;x++)ref[size_t(i)*n+j]+=a.p[size_t(i)*k+x]*b.p[size_t(x)*n+j];
    auto check=[&](){double error=0;for(size_t i=0;i<ref.size();i++){double d=std::abs(double(c.p[i])-ref[i]); if(!std::isfinite(c.p[i])||d>1e-3+1e-4*std::abs(ref[i])) throw std::runtime_error("verification failed");error=std::max(error,d);}return error;};
    experiment(m,n,k,rows,1,a.p,b.p,c.p); check();
    double single=experiment(m,n,k,rows,1,a.p,b.p,c.p); double e1=check();
    experiment(m,n,k,rows,count,a.p,b.p,c.p); check();
    double multi=experiment(m,n,k,rows,count,a.p,b.p,c.p); double e2=check();
    std::cout<<"{\"origin\":\"measured\",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"chunk_rows\":"<<rows<<",\"streams\":"<<count<<",\"single_stream_ms\":"<<single<<",\"multi_stream_ms\":"<<multi<<",\"max_abs_error\":"<<std::max(e1,e2)<<"}\n";
 } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
