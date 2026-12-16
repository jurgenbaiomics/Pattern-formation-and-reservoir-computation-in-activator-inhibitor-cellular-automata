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
//.\LogGoLStates.exe 500 100 1.0 1.0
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
        b[y*SIZE+x] = 1/(1+exp(-lb*bd));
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

    float lbf[] = {0.1,
 0.15,
 0.2,
 0.25,
 0.3,
 0.35,
 0.4,
 0.45,
 0.5,
 0.55,
 0.6,
 0.65,
 0.7,
 0.75,
 0.8,
 0.85,
 0.9,
 0.95,
 1.0,
 1.25,
 1.3,
 1.5,
 1.6,
 1.75,
 1.9,
 2.0,
 2.2,
 2.25,
 2.5,
 2.75,
 2.8,
 3.0,
 3.1,
 3.25,
 3.4,
 3.5,
 3.7,
 3.75,
 4.0,
 4.25,
 4.3,
 4.5,
 4.6,
 4.75,
 4.9,
 5.0,
 5.5,
 6.0,
 10.0,
 15.0,
 20.0,
 25.0,
 30.0};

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
        for (int ri = 2; ri < 6;ri++)
        {
          if (ra<ri)
          {
            string sra(std::to_string(ra));
            string sri(std::to_string(ri));
            //outputfile.open("C:/UCL Research/c++/cpp_results/LogTuringP/states_TuringP_"+sra+"_"+sri+"_"+slb+".txt");
            for (int iwa = 1; iwa < 11;iwa++)
            {
              for (int iwi = 1; iwi < 11;iwi++)
              {
                const double wa = iwa / 10.0;
                if (iwa>iwi){
                  const double wi = iwi / 10.0;
                  string swa(std::to_string(round(wa*10)/10).substr(0,3));
                  string swi(std::to_string(round(wi*10)/10).substr(0,3));
                  cout << "C:/UCL Research/c++/Param_SigmoidTuringP_"+siter+"/TuringP_"+sprob+"_"+slb+"/states/output_"+sra+"_"+sri+"_"+swa+"_"+swi+".txt" << endl;

                  outputfile.open("C:/UCL Research/c++/Param_SigmoidTuringP_"+siter+"/TuringP_"+sprob+"_"+slb+"/states/output_"+sra+"_"+sri+"_"+swa+"_"+swi+".txt");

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
