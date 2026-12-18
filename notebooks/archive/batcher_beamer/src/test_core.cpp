#include "batcher_core.hpp"
#include <algorithm>
#include <vector>
#include <random>
#include <iostream>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank,p; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&p);
    int q=1; while(q<p)q*=2;
    int cases=0;
    for(int n=1;n<=129;n++) {
        int b=1;while(b<(n+p-1)/p)b*=2;
        for(int kind=0;kind<6;kind++) {
            std::vector<int> global(p*b,INT_MAX), expected;
            if(rank==0) {
                std::mt19937 rng(20261125+n);
                for(int i=0;i<n;i++) {
                    if(kind==0)global[i]=static_cast<int>(rng()%2000001)-1000000;
                    if(kind==1)global[i]=i;
                    if(kind==2)global[i]=n-i;
                    if(kind==3)global[i]=7;
                    if(kind==4)global[i]=static_cast<int>(rng()%7)-3;
                    if(kind==5)global[i]=i%3==0?INT_MIN:(i%3==1?INT_MAX:0);
                }
                expected.assign(global.begin(),global.begin()+n);
                std::sort(expected.begin(),expected.end());
            }
            std::vector<int> local(b),other(b),buffer(b);
            MPI_Scatter(global.data(),b,MPI_INT,local.data(),b,MPI_INT,0,MPI_COMM_WORLD);
            batcherSort(local.data(),0,b);
            MPIData data{local.data(),other.data(),buffer.data(),b,rank,p};
            batcherSortMPI(data,0,q);
            MPI_Gather(local.data(),b,MPI_INT,global.data(),b,MPI_INT,0,MPI_COMM_WORLD);
            if(rank==0 && !std::equal(expected.begin(),expected.end(),global.begin())) {
                std::cerr<<"FAIL n="<<n<<" p="<<p<<" kind="<<kind<<'\n';
                MPI_Abort(MPI_COMM_WORLD,12);
            }
            ++cases;
        }
    }
    if(rank==0)std::cout<<"PASS,p="<<p<<",cases="<<cases<<'\n';
    MPI_Finalize();
}
