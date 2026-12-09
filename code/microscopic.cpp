// Exact finite-configuration kinetic Monte Carlo on the infinite cubic lattice.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

using Site = std::array<int,3>;

struct Observation { double split_time; size_t population; };

Observation observe(int h, double p, int radius, double horizon,
                   std::mt19937_64& rng) {
    std::vector<Site> occupied{{0,0,0}};
    std::exponential_distribution<double> exponential(1);
    std::uniform_real_distribution<double> uniform(0,1);
    double time = 0;
    while (time < horizon) {
        std::map<Site,int> neighbors;
        for (auto site : occupied) {
            for (int a=0;a<3;++a) {
                auto other = site;
                ++other[a];
                ++neighbors[other];
                other[a] -= 2;
                ++neighbors[other];
            }
        }
        std::vector<std::pair<Site,double>> cumulative;
        double total = 0;
        for (const auto& [site, count] : neighbors) {
            bool present = std::find(occupied.begin(),occupied.end(),site) != occupied.end();
            total += (h==2 ? count : 1) * (present ? 1-p : p);
            cumulative.emplace_back(site,total);
        }
        time += exponential(rng)/total;
        if (time>horizon) break;
        double choice = uniform(rng)*total;
        auto event = std::find_if(cumulative.begin(),cumulative.end(),
                                  [choice](const auto& x){return x.second>choice;});
        if(event==cumulative.end()) event=std::prev(cumulative.end());
        auto pos = std::find(occupied.begin(),occupied.end(),event->first);
        if (pos==occupied.end()) occupied.push_back(event->first);
        else occupied.erase(pos);
        if (radius>0 && occupied.size()==2) {
            for(int a=0;a<3;++a)
                if(std::abs(occupied[0][a]-occupied[1][a])>=radius) return {time,occupied.size()};
        }
    }
    return {INFINITY,occupied.size()};
}

int main(int argc, char** argv) {
    if(argc>1 && std::string(argv[1])=="population") {
        constexpr int trials=4000;
        std::cout<<"h\tp\tseed\ttrials\tsingles\tpairs\tthree_or_more\n";
        for(int h : {1,2}) for(int k : {0,1,2}) {
            double p=.005/std::pow(4,k);
            double rate=h==1 ? 4.854669943312 : 5.809606876155;
            double horizon=std::log(2)/(rate*p*p);
            uint64_t seed=195811+30*h+k;
            std::mt19937_64 rng(seed);
            int singles=0, pairs=0;
            for(int trial=0;trial<trials;++trial) {
                auto obs=observe(h,p,0,horizon,rng);
                singles += obs.population==1;
                pairs += obs.population==2;
            }
            std::cout<<h<<'\t'<<p<<'\t'<<seed<<'\t'<<trials<<'\t'<<singles
                     <<'\t'<<pairs<<'\t'<<(trials-singles-pairs)<<'\n'<<std::flush;
        }
        return 0;
    }
    constexpr int trials=3000;
    std::cout<<"h\tp\tR\tseed\ttrials\tsurvive_predicted_median\tsurvive_predicted_upper_quartile\n";
    for(int h : {1,2}) for(int radius : {3,6}) for(int k : {0,1,2}) {
        double p=0.02/std::pow(4,k);
        double rate = h==1 ? (radius==3 ? 6.3090537649 : 5.4743034446)
                           : (radius==3 ? 8.0270270270 : 6.7199086998);
        double median = std::log(2)/(rate*p*p);
        uint64_t seed=932811+100*h+10*radius+k;
        std::mt19937_64 rng(seed);
        int at_one=0, at_two=0;
        for(int trial=0;trial<trials;++trial) {
            double time=observe(h,p,radius,2*median,rng).split_time;
            at_one += time>median;
            at_two += time>2*median;
        }
        std::cout<<h<<'\t'<<p<<'\t'<<radius<<'\t'<<seed<<'\t'<<trials
                 <<'\t'<<at_one<<'\t'<<at_two<<'\n'<<std::flush;
    }
}
