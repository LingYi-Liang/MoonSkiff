#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include <stdexcept>
using namespace std;
constexpr int pages=16,host_pages=32;
using Table=array<int,pages>;
void require(bool v,const char* t){if(!v)throw runtime_error(t);}
Table draw(int r,std::mt19937& rng) {
    vector<int> cuts(pages-1),perm(r);
    std::iota(cuts.begin(),cuts.end(),1);
    std::shuffle(cuts.begin(),cuts.end(),rng);
    cuts.resize(r-1);
    cuts.push_back(0);
    cuts.push_back(pages);
    std::sort(cuts.begin(),cuts.end());
    std::iota(perm.begin(),perm.end(),0);
    std::shuffle(perm.begin(),perm.end(),rng);
    int off=std::uniform_int_distribution<int>(0,host_pages-pages-r+1)(rng);
    Table ids{};
    for (int i:perm) {
        for(int j=cuts[i];j<cuts[i+1];++j)ids[j]=off++;
        ++off;
    }
    require(off<=host_pages+1,"page map bounds");
    return ids;
}

int main(int argc,char** argv) {
    require(argc==2,"seed");
    mt19937 rng(stoul(argv[1]));
    vector<int> arms={0,1,2,3},runs={1,2,4,8,12,16};
    auto emit=[](int s,int r,int j,const Table& ids,const vector<int>& arms) {
        cout<<s<<" "<<r<<" "<<j;
        for (int a:arms) cout<<" "<<a;
        for (int a:ids) cout<<" "<<a;
        cout<<"\n";
    };
    for(int w=0;w<16;++w) emit(-1,8,w,draw(8,rng),arms);
    for(int s=0;s<6;s++) {
        shuffle(runs.begin(),runs.end(),rng);
        for(int r:runs) {
            Table prev{};
            for(int j=-2;j<7;j++) {
                Table ids=draw(r,rng);
                while(ids==prev)ids=draw(r,rng);
                prev=ids;
                shuffle(arms.begin(),arms.end(),rng);
                emit(s,r,j,ids,arms);
            }
        }
    }
}
