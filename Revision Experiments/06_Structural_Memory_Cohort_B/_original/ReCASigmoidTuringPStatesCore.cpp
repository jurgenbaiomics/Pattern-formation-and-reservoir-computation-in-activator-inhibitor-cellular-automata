#include <iostream>
#include <stdlib.h>
#include <unistd.h>
#include <time.h>
#include <fstream>
#include <cmath>
#include <string>
#include <sstream>
#include <set>
#include <tuple>
#include <ctime>
#include <algorithm>

// ************************************************************
// gcc LogTuringPStates.cpp -lstdc++ -o LogTuringPStates.exe
//
//.\ReCASigmoidTuringPStatesCore.exe 30 2 0.4 60 1 1 %%l %%a %%i %%w %%v
// Young DA 1984 A local activator-inhibitor model of vertebrate skin patterns. Mathematical Biosciences, 72, 51–58.
// ************************************************************

#define INDEX(x,y) ((x)+(WIDTH*(y)))
using namespace std;

void initRe(double *a, string s, int STRZ, long SIZE, int mode, float prob)
{
  int p1, p2, n, x, y, value, R;

  if (mode==0){
    for (int i = 0; i < SIZE*SIZE; i++)
    {
      a[i] = 0;
    }
  }

  char cstr[s.size()];
  s.copy(cstr, s.size() + 1);
  R = STRZ*(int(int(prob*SIZE*SIZE)/STRZ)+1);
  //cout << SIZE << " " << R << endl;
  int p[SIZE*SIZE];
  for (int i = 0; i < SIZE*SIZE; ++i)
  {
      p[i]=i;
  }
  random_shuffle(&p[0],&p[SIZE*SIZE]);
  // cout << "[";
  // for (int x = 0; x < R;x++)
  // {
  //     cout << p[x] << ",";
  // }
  // cout << "]";
  // cout << endl;

  for (unsigned i = 0; i < R; i++)
  {
    value = cstr[i%STRZ]-48;
    if (mode = 0){
      a[p[i]] = value;
    } else {
      if (a[p[i]] != value){
        a[p[i]] = 1;
      }
    }
  }
}

// Defining function to simulate cellular automata
void cellular_automata(double *a,double *b,int Ra,int Ri,float Wa,float Wi,float lb,long SIZE)
{
  int dx, dy, mx, my, i, j;
  float count, na, ni, bd;
  float state;

	for (long x = 0; x < SIZE; x++)
    {
      for (long y = 0; y < SIZE; y++)
      {
        na = 0;
        ni = 0;
        state = a[y*SIZE+x];
        for (dx = -Ra; dx < Ra+1; dx++)
        {
          for (dy = -Ra; dy < Ra+1; dy++)
          {
            mx = (((x+dx) % SIZE) + SIZE) % SIZE;
            my = (((y+dy) % SIZE) + SIZE) % SIZE;

            na += a[my*SIZE+mx];
          }
        }
        for (dx = -Ri; dx < Ri+1; dx++)
        {
          for (dy = -Ri; dy < Ri+1; dy++)
          {
            mx = (((x+dx) % SIZE) + SIZE) % SIZE;
            my = (((y+dy) % SIZE) + SIZE) % SIZE;

            ni += a[my*SIZE+mx];
          }
        }
        bd = Wa*na - Wi*ni;
        b[y*SIZE+x] = 1/(1+exp(-lb*bd));
      }
    }
    for (int i = 0; i < SIZE*SIZE; i++) {
      a[i] = b[i];
    }
}

// main function
int main(int argc, char** argv)
{
    int n, loop;
    double *a, *b;
    float sum, prob;
    long STRZ=4;
    long SIZE=atof(argv[1]);
    float lb1=atof(argv[5]);
    float lb2=atof(argv[6]);
    int ilb=atof(argv[7]);
    int ra=atof(argv[8]);
    int ri=atof(argv[9]);
    int iwa=atof(argv[10]);
    int iwi=atof(argv[11]);

    string sDp(std::to_string(int(atof(argv[4]))));
    string fn = "5_bit_"+sDp+"_dist_32";
    cout << fn << endl;

    // allocating space for grid
    a=(double*)malloc(SIZE*SIZE*sizeof(double));
    b=(double*)malloc(SIZE*SIZE*sizeof(double));

    const double lb = lb1 + ilb / lb2;
    // initialising grid with a random state
    prob = atof(argv[3]);

    ofstream outputfile;
    string slb(std::to_string(lb));
    string str2 = ".";
    string str3 = "_";

      string sra(std::to_string(ra));
      string sri(std::to_string(ri));

      const double wa = iwa / 10.0;
      const double wi = iwi / 10.0;

      string swa(std::to_string(wa));
      string swi(std::to_string(wi));

        if (1==1){
        //if (ra<ri && iwa>iwi){
            outputfile.open("cpp_results/SigmoidTuringP/"+fn+"/states_TuringP_"+sra+"_"+sri+"_"+swa+"_"+swi+"_"+slb+".txt");
            //cout << "cpp_results/SigmoidTuringP/"+fn+"/states_TuringP_"+sra+"_"+sri+"_"+swa+"_"+swi+"_"+slb+".txt" << endl;
            n = 1;
            std::ifstream myfile;
            myfile.open(fn);
            std::string myline;
            //cout << lb << "_" << ra << "_" << ri << "_" << wa << "_" << wi << endl;

            if ( myfile.is_open() ) {
              while ( myfile ) { // equivalent to myfile.good()
              std::getline (myfile, myline);
              string arr[2];
              int i = 0;
              stringstream ssin(myline);
              while (ssin.good() && i < 2){
                  ssin >> arr[i];
                  ++i;
              }
              if (myline.length() >0)
              {

                if (n == 1)
                {
                  initRe(a,arr[0],STRZ,SIZE,0,prob);
                }
                else {
                  initRe(a,arr[0],STRZ,SIZE,1,prob);
                }
                loop = atof(argv[2]);
                outputfile << lb << " "<< ra << " " << ri << " " << wa << " " << wi << " ";
                while (loop > 0)
                {
                  cellular_automata(a,b,ra,ri,wa,wi,lb,SIZE);
                  for (int x = 0; x < SIZE*SIZE;x++)
                  {
                      outputfile << a[x] << " ";
                  }
                  loop--;
                }
                outputfile << endl;
              }
              n += 1;
              }
              myfile.close();
            }
            else {
              std::cout << "Couldn't open file\n";
            }
            outputfile.close();
          }
        //}
      //}
    //}
    //deallocating the space
    free(a);
    free(b);
    return 0;
    // End of the Program
}
