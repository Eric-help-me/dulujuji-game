/* Standalone test driver, built against hzyhhzy/KataGomo/Dulujuji.
   Coordinates in the video run a..j from left to right, 1..10 from top to bottom. */
#include "game/boardhistory.h"
#include "game/graphhash.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <stdexcept>
#include <vector>
using namespace std;
static void check(bool ok, string why) { if(!ok) throw runtime_error(why); }
static Loc at(int x, int y) {return Location::getLoc(x,9-y,10);}
static Loc cell(string s) {return at(s[0]-'a',stoi(s.substr(1))-1);}
static string nameOf(Loc x){return string(1,char('a'+Location::getX(x,10)))+to_string(10-Location::getY(x,10));}
static array<Loc,100> cells;
static int options(const Board& b, Loc* a) {
  int n=0;
  for(Loc p:cells) if(b.isLegal(p,b.nextPla)) a[n++]=p;
  return n;
}
static void replay() {
  Board b(10,10);
  BoardHistory h(b,b.nextPla,Rules());
  check(b.findPiece(P_BLACK)==cell("e5") && b.findPiece(P_WHITE)==cell("f6"),"start");
  const char* log[]={"e4","f5","g6","d3","f3","e7","g4","e2","c1","g5","f4","b1",
    "c3","e4","g8","c4","f7","h9","i9","i8","g7","j9","i10","g8","f7","h10","i9","e6","i4","i10"};
  const int cnt[15]={24,28,27,79,15,56,10,63,59,10,85,3,76,2,82};
  for(int i=0;i<30;i++){
    check(!h.isGameFinished,"early stop");
    check(b.stage==i%2 && b.nextPla==((i/2)%2?P_WHITE:P_BLACK),"phase/player");
    Loc a[100];
    const int n=options(b,a);
    check(n==(i%2?98-i/2:cnt[i/2]),"legal move count, step "+to_string(i+1));
    if(i==20){
      int wins=0,pairs=0;
      for(int u=0;u<n;u++){
        Board m=b;
        m.playMoveAssumeLegal(a[u],m.nextPla);
        Loc walls[100];
        int nw=options(m,walls);
        for(int v=0;v<nw;v++){
          Board c=m;
          c.playMoveAssumeLegal(walls[v],c.nextPla);
          Loc reply[100];
          bool winning = (options(c,reply)==0);
          bool expected=(walls[v]==cell("j9") && Location::getY(a[u],10)==0) ||
                        (walls[v]==cell("i10") && Location::getX(a[u],10)==9);
          check(expected==winning,"mismatch in mate list");
          pairs++; wins+=winning;
        }
      }
      cout<<"Turn 11: "<<wins<<"/"<<pairs<<" immediate wins"<<endl;
      check(wins==16 && pairs==7480,"turn 11");
    }
    Loc p = cell(log[i]);
    Player player=b.nextPla;
    check(h.isLegal(b,p,player),"illegal "+nameOf(p));
    h.makeBoardMoveAssumeLegal(b,p,player);
    b.checkConsistency();
    check(h.presumedNextMovePla==b.nextPla,"player history");
    check(GraphHash::getGraphHash(h,b.nextPla)==GraphHash::getGraphHashFromScratch(h,b.nextPla),"graph replay");
  }
  Loc list[100];
  check(options(b,list)==0 && b.nextPla==P_WHITE,"white should have no squares");
  if(!h.isGameFinished) {
    check(h.isLegal(b,Board::PASS_LOC,P_WHITE),"expected terminal pass");
    h.makeBoardMoveAssumeLegal(b,Board::PASS_LOC,P_WHITE);
    cout<<"No square left: engine consumes terminal PASS"<<endl;
  }
  check(h.isGameFinished && h.winner==P_BLACK,"wrong winner");
  cout<<"Replay OK: 15 turns, all 30 actions and player switches verified. Black wins."<<endl;
}
// One independent seed per replica, shared across choices of the first wall.
// Condition on the same first move e4. No trained model, neither player searches.
static bool randomFinish(Board b,unsigned seed) {
  minstd_rand rng(seed);
  Loc a[100];
  for(int i=0;i<=194;i++) {
    int n=options(b,a);
    if(!n) {check(b.stage==0,"no place for wall");return b.nextPla==P_WHITE;}
    int k=uniform_int_distribution<int>(0,n-1)(rng);
    b.playMoveAssumeLegal(a[k],b.nextPla);
  }
  throw runtime_error("game exceeded 98 turns");
}
int main(int argc, char**argv){
  Board::initHash();
  for(int i=0;i<100;i++) cells[i]=at(i%10,i/10);
  replay();
  if(argc==1) return 0;
  check(argc==3,"arguments: [replicas output.csv]");
  int reps=stoi(argv[1]);check(reps>0 && reps<1000000,"replicas range");
  Board m(10,10); m.playMoveAssumeLegal(cell("e4"),P_BLACK);
  Loc walls[100];int n=options(m,walls);check(n==98,"first wall count");
  vector<int> wins(n),mobility(n),first(n);
  #pragma omp parallel for schedule(dynamic)
  for(int k=0;k<n;k++) {
    Board b=m;
    b.playMoveAssumeLegal(walls[k],P_BLACK);
    Loc moves[100];mobility[k]=options(b,moves);
    int w=0;
    for(int r=0;r<reps;r++) {
      if(r==reps/2) first[k]=w;
      w+=randomFinish(b,(unsigned)((uint64_t(r+1)*2654435761ULL+507451ULL)%2147483646ULL)+1);
    }
    wins[k]=w;
  }
  ofstream out(argv[2]);
  check(out.good(),"output");
  out<<"first_move,wall,white_destinations,black_wins,replicas,black_win_rate,wins_first_half,wins_second_half\n";
  for(int k=0;k<n;k++)
    out<<"e4,"<<nameOf(walls[k])<<","<<mobility[k]<<","<<wins[k]<<","<<reps<<","<<(double(wins[k])/reps)<<","<<first[k]<<","<<wins[k]-first[k]<<"\n";
  cout<<"Experiment complete: 98 walls x "<<reps<<" uniform-random continuations."<<endl;
}
