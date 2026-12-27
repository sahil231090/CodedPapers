#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
// mode 0 bookTicker: update_id,bid,bidqty,ask,askqty,transaction_time,event_time
// mode 1 aggTrades: agg_id,price,qty,first,last,transact_time,is_buyer_maker
// stdin CSV with header. stdout: t_sec_from_day_start,T,mu,sigma,price,n_obs
static double parzen(double x){ x=fabs(x); if(x<=0.5) return 1-6*x*x+6*x*x*x; if(x<=1){double u=1-x; return 2*u*u*u;} return 0; }
int main(int argc,char**argv){
 int mode=argc>1?atoi(argv[1]):0;
 double day_start_ms=argc>2?atof(argv[2]):0;
 const double hmu=5.0, hsig=25.0, K2=0.5; const int L=14, K=3;
 double w[15]; for(int l=1;l<=L;l++) w[l]=parzen((double)l/L);
 char *line=NULL; size_t cap=0; ssize_t len;
 // header
 if(getline(&line,&cap,stdin)<0) return 0;
 double p_ring[64]={0}; double r_ring[64]={0}; double rt_ring[64]={0};
 long n=0; double t_prev=-1; double mu_state=0; double G[15]={0};
 double next_eval=1500.0; // sec from day start
 double last_price=0; long nobs=0; long dropped=0;
 double t_last_ret=-1;
 while((len=getline(&line,&cap,stdin))>0){
   // parse fields by commas using strtod pointers
   char *s=line; double f[8]; int nf=0;
   while(nf<8 && *s){ char *end; f[nf]=strtod(s,&end); if(end==s) break; nf++; s=end; if(*s==',') s++; else break; }
   if(nf<6) continue;
   double price, tms;
   if(mode==0){ double bid=f[1], ask=f[3]; tms=f[5];
     if(!(bid>0 && ask>bid) || (ask-bid)/((ask+bid)/2)>0.001){dropped++; continue;}
     price=(bid+ask)/2;
   } else { price=f[1]; tms=f[5]; if(!(price>0)){dropped++; continue;} }
   double tsec=(tms-day_start_ms)/1000.0;
   if(tsec<0 || tsec>=86400) continue;
   // emit evals strictly before this obs time? eval at time t uses obs <=t; emit evals < tsec using state decayed to eval
   while(next_eval < tsec && next_eval < 86400){
     double te=next_eval/60.0;
     double mu = (t_last_ret>=0? exp(-(te-t_last_ret)/hmu)*mu_state:0)/hmu;
     double var=0;
     double decay = t_last_ret>=0? exp(-2*(te-t_last_ret)/hsig):0;
     var = decay*G[0]/(hsig*K2);
     for(int l=1;l<=L;l++) var += 2*w[l]*decay*G[l]/(hsig*K2);
     double sigma = var>0? sqrt(var):0;
     double T = sigma>0? sqrt(hmu/K2)*mu/sigma:0;
     printf("%.0f,%.6f,%.8f,%.8f,%.4f,%ld\n",next_eval,T,mu,sigma,last_price,nobs);
     next_eval+=5.0;
   }
   last_price=price; nobs++;
   double p=log(price);
   p_ring[n%64]=p;
   if(n>=2*K-1){
     double r=0; for(int a=0;a<K;a++) r+=p_ring[(n-a)%64]-p_ring[(n-K-a)%64];
     double tmin=tsec/60.0;
     if(t_last_ret>=0){
       double dt=tmin-t_last_ret;
       mu_state*=exp(-dt/hmu);
       double gd=exp(-2*dt/hsig);
       for(int l=0;l<=L;l++) G[l]*=gd;
     }
     mu_state+=r;
     G[0]+=r*r;
     for(int l=1;l<=L;l++){
       if(n-(2*K-1)>=l){ double rl=r_ring[(n-l)%64]; double tl=rt_ring[(n-l)%64];
         G[l]+=exp(-(tmin-tl)/hsig)*r*rl; }
     }
     r_ring[n%64]=r; rt_ring[n%64]=tmin; t_last_ret=tmin;
   }
   n++; t_prev=tsec;
 }
 while(next_eval<86400){
   double te=next_eval/60.0;
   double mu=(t_last_ret>=0?exp(-(te-t_last_ret)/hmu)*mu_state:0)/hmu;
   double decay=t_last_ret>=0?exp(-2*(te-t_last_ret)/hsig):0;
   double var=decay*G[0]/(hsig*K2);
   for(int l=1;l<=L;l++) var+=2*w[l]*decay*G[l]/(hsig*K2);
   double sigma=var>0?sqrt(var):0; double T=sigma>0?sqrt(hmu/K2)*mu/sigma:0;
   printf("%.0f,%.6f,%.8f,%.8f,%.4f,%ld\n",next_eval,T,mu,sigma,last_price,nobs);
   next_eval+=5.0;
 }
 fprintf(stderr,"nobs=%ld dropped=%ld\n",nobs,dropped);
 return 0;
}
