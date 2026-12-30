// LD_PRELOAD sampling profiler of the main thread: gcc -shared -fPIC -O2 -o prof.so prof.c -ldl -lrt
// SIGUSR2 starts it; PROF_OUT gets /proc/self/maps and the raw stacks at exit
#define _GNU_SOURCE
#include <execinfo.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
#define D 28
#define N 120000
static void * st[N][D]; static int dep[N]; static volatile int n; static timer_t t; static int pid;
static void on(int s){ if(n<N){ dep[n]=backtrace(st[n],D); n++; } }
static void start(int s){ struct itimerspec i={{0,400000},{0,400000}}; n=0; timer_settime(t,0,&i,0); }
static void stop(void){ if(getpid()!=pid) return; struct itimerspec i={{0,0},{0,0}}; timer_settime(t,0,&i,0);
  const char*o=getenv("PROF_OUT"); if(!o||!n) return; FILE*f=fopen(o,"w"); FILE*m=fopen("/proc/self/maps","r"); char b[4096]; while(fgets(b,sizeof b,m)) if(strstr(b,"r-xp")) fprintf(f,"M %s",b);
  for(int k=0;k<n;k++){ fprintf(f,"S"); for(int j=2;j<dep[k];j++) fprintf(f," %lx",(long)st[k][j]); fprintf(f,"\n"); } fclose(f); }
__attribute__((constructor)) static void init(void){ if(!getenv("PROF_OUT")||!strstr(program_invocation_short_name,"llama-server")) return; pid=getpid(); void*w[4]; backtrace(w,4);
  struct sigaction a={0}; a.sa_flags=SA_RESTART; a.sa_handler=on; sigaction(SIGRTMIN+9,&a,0); a.sa_handler=start; sigaction(SIGUSR2,&a,0);
  struct sigevent e={0}; e.sigev_notify=SIGEV_THREAD_ID; e.sigev_signo=SIGRTMIN+9; e._sigev_un._tid=pid; timer_create(CLOCK_MONOTONIC,&e,&t); atexit(stop); }
