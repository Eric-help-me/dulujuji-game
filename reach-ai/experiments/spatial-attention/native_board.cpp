// Original Dulujuji rule engine, compiled unchanged except this C ABI adapter.
#include "game/board.h"
#include "game/boardhistory.h"
#include "game/gamelogic.h"
#include "neuralnet/nninputs.h"
#include <mutex>
#include <algorithm>
struct State {
 Board b;
 BoardHistory h;
 State(): b(10,10), h(b,b.nextPla,Rules()) {}
};
static std::once_flag once;
extern "C" {
void* dj_new() { std::call_once(once,[]{Board::initHash();}); return new State(); }
void dj_delete(void* p) { delete static_cast<State*>(p); }
int dj_player(void* p) {return static_cast<State*>(p)->b.nextPla;}
int dj_stage(void* p) {return static_cast<State*>(p)->b.stage;}
int dj_winner(void* p) {auto& s=*static_cast<State*>(p); return s.h.isGameFinished ? int(s.h.winner) : -1;}
void* dj_child(void* p,int m) {
 auto& s=*static_cast<State*>(p);
 if(s.h.isGameFinished || m<0 || m>100) return nullptr;
 Loc l=NNPos::posToLoc(m,10,10,10,10);
 if(!s.h.isLegal(s.b,l,s.b.nextPla)) return nullptr;
 State* t=new State(s);
 t->h.makeBoardMoveAssumeLegal(t->b,l,t->b.nextPla);
 return t;
}
int dj_input(void* p,float* spatial,float* global, unsigned char* legal) {
 auto& s=*static_cast<State*>(p);
 if(s.h.isGameFinished) return 0;
 MiscNNInputParams params;
 NNInputs::fillRowV7(s.b,s.h,s.b.nextPla,params,10,10,false,spatial,global);
 int n=0;
 for(int i=0;i<100;i++){
  legal[i]=s.h.isLegal(s.b,NNPos::posToLoc(i,10,10,10,10),s.b.nextPla);
  n+=legal[i];
 }
 // Original nneval.cpp suppresses PASS whenever any regular move exists.
 legal[100]=(n==0);
 return n+legal[100];
}
}
