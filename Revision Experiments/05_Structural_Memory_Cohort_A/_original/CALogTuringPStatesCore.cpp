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
// gcc CALogTuringPStatesCore.cpp -lstdc++ -o CASigmoidTuringPStatesCore.exe
//
//.\CALogTuringPStatesCore.exe 80 30 0.5
//
// ************************************************************

#define INDEX(x,y) ((x)+(WIDTH*(y)))
using namespace std;

void randomGridUniform(double *a,long SIZE, float prob)
{
  //srand(time(NULL));

  for (int i = 0; i < SIZE*SIZE; i++)
  {
    if((double)rand() / RAND_MAX<=prob)
    {
      a[i] = (double)rand() / RAND_MAX;
    }
    else {
      a[i] = 0;
    }
  }
}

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
  int p[SIZE*SIZE];
  for (int i = 0; i < SIZE*SIZE; ++i)
  {
      p[i]=i;
  }
  random_shuffle(&p[0],&p[SIZE*SIZE]);

  for (unsigned i = 0; i < R; i++)
  {
    // Insert selected pairs
    //cout << "[" << x << "," << y << "]" << ",";
    //cout << "(" << p[i] << ") ";

    value = cstr[i%STRZ]-48;
    //cout << value << " ";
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
void cellular_automata(double *a,double *b,int Ra,int Ri,float Wa,float Wi,float lb,long SIZE) //,long numepochs)
{
  int dx, dy, mx, my, i, j; //,loop = numepochs;
  float count, na, ni, bd;
  float state;

	// number of new states that is to be generated
  //while (loop > 0)
  //{
    // evaluating a cell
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
            //cout << y << " " << x << " " << (y + dy) << " " << (x+dx) << ": " << my << " " << mx << " " << na << endl;
          }
        }
        for (dx = -Ri; dx < Ri+1; dx++)
        {
          for (dy = -Ri; dy < Ri+1; dy++)
          {
            mx = (((x+dx) % SIZE) + SIZE) % SIZE;
            my = (((y+dy) % SIZE) + SIZE) % SIZE;

            ni += a[my*SIZE+mx];
            //cout << y << " " << x << " " << (y + dy) << " " << (x+dx) << ": " << my << " " << mx << " " << ni << endl;

          }
        }
        bd = Wa*na - Wi*ni;
        b[y*SIZE+x] = state;

        if(bd > 0)
        {
            b[y*SIZE+x] = state + lb*(1-state);
        }
        else
        {
            b[y*SIZE+x] = state - lb*state;
        }
      }
    }
    //loop--;
    // Copy buffer to array
    for (int i = 0; i < SIZE*SIZE; i++) {
      a[i] = b[i];
    }
  //}
}

// main function
int main(int argc, char** argv)
{
    long SIZE=atof(argv[1]);

    double *a, *b;
    float lb, prob;
    int iter, loop;

    //srand(time(0));

    // allocating space for grid
    a=(double*)malloc(SIZE*SIZE*sizeof(double));
    b=(double*)malloc(SIZE*SIZE*sizeof(double));

    float lbf[] = {-3.   , -2.5  , -2.   , -1.5  , -1.   , -0.75 , -0.5  , -0.4  ,
         -0.3  , -0.2  , -0.1  ,  0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08,
         0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.175, 0.18, 0.19, 0.2, 0.21, 0.212, 0.22, 0.23, 0.24,
         0.25 ,  0.272,  0.3  ,  0.31 ,  0.312,  0.32 ,  0.325,  0.33 ,
          0.34 ,  0.35 ,  0.355,  0.36 ,  0.37 ,  0.38 ,  0.388,  0.39 ,
          0.4  ,  0.41 ,  0.42 ,  0.43 ,  0.44 ,  0.45 ,  0.46 ,  0.47 ,
          0.48 ,  0.49 ,  0.5  ,  0.51 ,  0.53 ,  0.54 ,  0.56 ,  0.58 ,
          0.59 ,  0.6  ,  0.61 ,  0.63 ,  0.64 ,  0.66 ,  0.67 ,  0.69 ,
          0.7  ,  0.75 ,  0.8  ,  0.825,  0.85 ,  0.875,  0.9  ,  0.925,
          0.95 ,  0.975,  1.   ,  1.05 ,  1.1  ,  1.35 ,  1.38 ,  1.4  ,
          1.42 ,  1.45 ,  1.47 ,  1.5  ,  1.505,  1.51 ,  1.52 ,  1.525,
          1.53 ,  1.54 ,  1.545,  1.55 ,  1.555,  1.56 ,  1.565,  1.57 ,
          1.575,  1.58 ,  1.585,  1.59 ,  1.595,  1.6  ,  1.605,  1.61 ,
          1.62 ,  1.65 ,  1.68 ,  1.7  ,  1.73 ,  1.75 ,  1.76, 1.77, 1.78, 1.79, 1.8,
          1.81, 1.82, 1.83 , 1.84, 1.85, 1.86, 1.87, 1.88, 1.89, 1.9 , 1.91, 1.92, 1.93, 1.94,
          1.95, 1.96, 1.97, 1.98, 1.99, 2.0, 2.25,  2.5,  2.75,  3.,
          3.25 ,  3.5  ,  3.75 ,  4.   ,  4.25 ,  4.5  ,  5.15 ,  5.35};

    for (int ilb = 0; ilb < (end(lbf)-begin(lbf));ilb++){
      const float lb = lbf[ilb]; //ilb / 10.0;
  	  // initialising grid with a random state
      prob = atof(argv[3]);
      iter = atof(argv[2]);
      string siter(std::to_string(iter));
      string sprob(std::to_string(round(prob*10)/10).substr(0,3));
      sprob.replace(1, 1, "");

      ofstream outputfile;
      string slb(std::to_string(ilb));
      string str2 = ".";
      string str3 = "_";


      for (int ra = 1; ra < 5;ra++)
      {
        for (int ri = 1; ri < 6;ri++)
        {
          if (1==1)
          //if (ra<ri)
          {
            string sra(std::to_string(ra));
            string sri(std::to_string(ri));
            //outputfile.open("C:/UCL Research/c++/cpp_results/LogTuringP/states_TuringP_"+sra+"_"+sri+"_"+slb+".txt");
            for (int iwa = 1; iwa < 11;iwa++)
            {
              for (int iwi = 1; iwi < 11;iwi++)
              {
                const double wa = iwa / 10.0;
                if (1==1){
                //if (iwa>iwi){
                    const double wi = iwi / 10.0;
                  string swa(std::to_string(round(wa*10)/10).substr(0,3));
                  string swi(std::to_string(round(wi*10)/10).substr(0,3));
                  cout << "C:/UCL Research/c++/Param_LogTuringP_"+siter+"/TuringP_"+sprob+"_"+slb+"/states/output_"+sra+"_"+sri+"_"+swa+"_"+swi+".txt" << endl;

                  outputfile.open("C:/UCL Research/c++/Param_LogTuringP_"+siter+"/TuringP_"+sprob+"_"+slb+"/states/output_"+sra+"_"+sri+"_"+swa+"_"+swi+".txt");

                  randomGridUniform(a,SIZE,prob);

                  loop = atof(argv[2]);
                  //outputfile << lb << " "<< ra << " " << ri << " " << wa << " " << wi << " ";
                  while (loop > 0)
                  {
                    cellular_automata(a,b,ra,ri,wa,wi,lb,SIZE);

                    loop--;
                  }
                  for (int x = 0; x < SIZE*SIZE;x++)
                  {
                      outputfile << a[x] << " ";
                  }
                  outputfile << endl;
                  outputfile.close();
                }
              }
            }
            //outputfile.close();
          }
        }
      }
    }
	//deallocating the space
  free(a);
  free(b);
  return 0;
  // End of the Program
}
