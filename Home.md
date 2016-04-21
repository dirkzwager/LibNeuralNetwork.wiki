Welcome to the LibNeuralNetwork wiki!

LibNeuralNetwork is a C++ library containing a collection of algorithms you can use to train Neural Networks. It offers a couple of Neural Networks both supervised and unsupervised.

# Supervised Neural Networks
## Feedforward Neural Network
### Backgrounds
Feedforward Neural Networks (FFNN) are historically very important types of Neural Networks and come in several forms like for example Single Layer and Mulilayer Perceptrons. LibNeuralNetwork allows you to define a Multilayer Perceptron Network and train it through backpropagation of error (you can also define a Single Layer Perceptron Network but this will not allow you to learn cool non-linear functions...). 
### Example
A classical problem in the Neural Network literature is the XOR problem. For this example we will train the network to solve this problem. First construct a training set by creating an asci text file containing a static xor pattern as follows: 

1 0 1 0 1 1 1 0 0 0 0 0 1 1 0 0 1 1 0 1 1 1 0 1 0 0 0 0 0 0 1 0 

Next create your FFNN

	//setup bpn network for the static XOR problem.
	void initBpnTraining(const int& nepochs, const int& ppepoch,
			     const string& trn_file, 
			     const string& cls_file, 
			     const string& tst_file,
			     const string& log_file) {
	  double avg_error = 0;
	  BackpropNetwork  bpn;
	  //setup a network with 2 input units 2 hidden units and 1 output unit.
	  bpn.setupNet(2,2,1);
	  bpn.randomnizeWeights();

	  //train the network.
	  trainBpn(bpn,nepochs,trn_file,log_file,avg_error);
	  bpn.saveWeights("bpn.w");

	  //test performance.
	  double cls_error = tstBpn(bpn,tst_file,cls_file);
	  string cerr = double2str(cls_error);
	  string serr = double2str(avg_error);

	  //plot training error to gnuplot.
	  GnuPlot logplot;
	  logplot.writeExpr("set title 'Figure 3 - mlp training performance (" + serr + ")'");
	  logplot.writeExpr("set xlabel 'Epoch (" + double2str((double)ppepoch) + ")'");
	  logplot.writeExpr("set ylabel 'Mean Square Error'");
	  logplot.writeExpr("plot '" + log_file + "' using 1:2 title 'Average Epoch MSE' with lines"); 

	  //plot classification performance to gnuplot.
	  GnuPlot clsplot;
	  clsplot.writeExpr("set title 'Figure 5 - mlp classification performance (" + cerr + ")'");
	  clsplot.writeExpr("set border 2");
	  clsplot.writeExpr("set pointsize 2");
	  clsplot.writeExpr("set xlabel 'Pattern'");
	  clsplot.writeExpr("plot '" + cls_file + "' using 1:2 title 't1', '" + cls_file + "' using 1:3 title 't2', '" + cls_file + "' using 1:6 title 'f(t)' with lines ");
	}

Next train you FFNN

	//train a bpn on the static XOR problem for x epochs.
	void trainBpn(BackpropNetwork& bpn, const int& epochs, 
		      const string& trnfile, const string& logfile, double& avg_error) {
	  ifstream is(trnfile.c_str());

	  if (!is.good()) {
	    cout << "Unable to locate trnfile" << endl;
	    return;
	  }

	  ofstream os(logfile.c_str()); 

	  Vector<double> pat(2);
	  Vector<double> tar(1);

	  int n_patterns = 0;

	  while (is >> pat >> tar) n_patterns++;

	  resetStream(is);

	  const int tot_n_patterns = n_patterns*epochs;

	  //just lrate from 1 to 0.
	  const double da = 1.0/(tot_n_patterns-1);
	  double a = 1.0;

	  double error = 0;
	  double cnt = 0;

	  os << 0 << " " << tstBpn(bpn,trnfile) << endl;

	  for (int e=1; e<epochs; e++) { 
	    while (is >> pat >> tar) {
	      bpn.setPattern(pat,tar);
	      //prop pattern forward through the network.
	      bpn.propForward();
	      //prop the error gradient back through the network.
	      bpn.propBackward(error);
	      //update weights according to lrate = a.
	      bpn.updateWeights(a);
	      avg_error += error;
	      //update lrate.
	      if ((a-da) > 0) 
		a = a-da;
	      else a = 0;
	      cnt++;
	    }
	    avg_error /= double(n_patterns);
	    os << e << " " << avg_error << endl;
	    resetStream(is);
	  }
	  is.close();
	  os.close();
	}

Finally test your FFNN

    //test a bpn on the static XOR problem and write result to file.
	double tstBpn(BackpropNetwork& bpn, const string& tstfile, const string& logfile) {
	  ifstream is(tstfile.c_str());

	  if (!is.good()) {
	    cout << "Unable to locate tstfile" << endl;
	    return -1;
	  }

	  ofstream os(logfile.c_str()); 

	  Vector<double> pat(2);
	  Vector<double> tar(1);

	  double error = 0, tot_error = 0;

	  int i=0;
	  double cnt = 0;
	  while (is >> pat >> tar) {
	      bpn.setPattern(pat,tar);
	      //prop pattern forward through the network.
	      bpn.propForward();
	      //prop the error gradient back through the network.
	      bpn.propBackward(error);
	      tot_error += error;
	      //write to file.
	      os << cnt++ << " " 
		 << pat << " " 
		 << tar << " " 
		 << error << " " 
		 << bpn.readOut() << endl;
	  }

	  is.close();
	  os.close();
	  return tot_error/cnt;
	}

## Recurrent Neural Network
### Backgrounds
Recurrent Neural Networks (RNN's) are a special type of FFNN and are pretty neat things as they can be thought of as having a memory which makes them very suitable for time series analysis. Similar to a FFNN the network is trained using Backpropagation but a RNN has a special hidden layer that contains the input to the network at t-1. In this way the network is able to correlate inputs to the network over time.
### Example
A classical problem in the Neural Network literature is the XOR problem. For this example we will train the network to solve this problem. First construct a training set by creating an asci text file containing a temporal xor pattern as follows: 

1 0 1 1 1 0 1 1 0 0 0 0 1 1 0 0 1 1 0 1 1 1 0 1 0 0 0 0 0 0 1 0 

Next Init the Neural Network as follows:

	void initSrnTraining(const int& nepochs, const int& ppepoch,
	     const string& trn_file, 
	     const string& cls_file, 
	     const string& tst_file,
	     const string& log_file) {

  
	  double avg_error = 0;
	  RecurrentNetwork srn;
	  //setup a network with 1 input unit, 2 hidden units and 1 output unit
	  srn.setupNet(1,2,1);
	  srn.randomnizeWeights();

	  double init_error = tstSrn(srn,tst_file);//random performance

	  //train network.
	  trainSrn(srn,nepochs,trn_file,log_file,avg_error);
	  srn.saveWeights("srn.w");

	  //compute classification performance.
	  double cls_error = tstSrn(srn,tst_file,cls_file);

	  //present 20 patterns for 1000 times and average result. 
	  avgError(srn,1000,20);
	  
	  //plot training error with gnuplot.
	  GnuPlot logplot;
	  logplot.writeExpr("set xlabel 'Epoch'");
	  logplot.writeExpr("set ylabel 'Sum Square Error'");
	  logplot.writeExpr("plot '" + log_file + "' using 1:2 title 'Average Epoch SSE' with lines");
	  //plot classification error with gnuplot.
	  GnuPlot clsplot;  
	  clsplot.writeExpr("set border 2");
	  clsplot.writeExpr("set pointsize 2");
	  clsplot.writeExpr("set xtic 3");
	  clsplot.writeExpr("set grid");
	  clsplot.writeExpr("set xlabel 'Pattern'");
	  clsplot.writeExpr("plot '" + cls_file + "' using 1:2 title 't', '" + cls_file + "' using 1:4 title 'SSE' with lines, '" + cls_file + "' using 1:5 title 'f(t)' with lines");

	  cout << "init_error: " << init_error << endl << " cls_error: " << cls_error << endl;
	}

Then train the Neural Network as follows:
 
        //train a srn on the temporal xor-problem for x epochs.
	void trainSrn(RecurrentNetwork& srn, const int& epochs, 
		      const string& trnfile, const string& logfile, double& avg_error) {
	  const double a0 = .9;//begin value of the learning rate.
	  const double a1 = .0;//end value of the learning rate.

	  ifstream is(trnfile.c_str());
	  
	  if (!is.good()) {
	    cout << "Unable to locate trnfile" << endl;
	    return;
	  }
	  
	  ofstream os(logfile.c_str()); 
	  
	  Vector<double> pat(1);
	  Vector<double> tar(1);

	  int n_patterns = -1;

	  while (is >> pat) n_patterns++;
	  resetStream(is);

	  const int tot_n_patterns = n_patterns*epochs;
	  const double da = (a0-a1)/(tot_n_patterns-1);
	  
	  double a = a0;
	  double error = 0;
	  double cnt = 0;

	  os << 0 << " " << tstSrn(srn,trnfile)  << endl;

	  for (int e=1; e<=epochs; e++) {
	    is >> pat >> tar;
	    while (!is.eof()) {   
	      srn.setPattern(pat,tar);
	      //prop pattern forward through the network.
	      srn.propForward();
	      //prop the error gradient back through the network.
	      srn.propBackward(error);
	      //update weights with lrate = a.
	      srn.updateWeights(a);
	      avg_error += error;
	      //update lrate.
	      if ((a-da) > a1) 
		a = a-da;
	      else a = a1;
	      cnt++;
	      pat = tar;
	      is >> tar;
	    }
	    avg_error /= double(n_patterns);
	    os << e << " " << avg_error << endl;
	    resetStream(is);
	  }
	  is.close();
	  os.close();
	}

Finally you can test your RNN as follows:

         //test a srn on a pattern sequence without writing the results to a file.
	double tstSrn(RecurrentNetwork& srn, const string& tstfile) {
	  ifstream is(tstfile.c_str());
	  
	  if (!is.good()) {
	    cout << "Unable to locate tstfile" << endl;
	    return -1;
	  }
	  
	  Vector<double> pat(1);
	  Vector<double> tar(1);

	  double error = 0, tot_error = 0;
	  double cnt = 0;

	  is >> pat >> tar;
	  while (!is.eof()) {      
	    srn.setPattern(pat,tar);
	    srn.setPattern(pat,tar);
	    //prop pattern forward through the network.
	    srn.propForward();
	    //prop the error gradient back through the network.
	    srn.propBackward(error);
	    tot_error += error;
	    pat = tar;
	    is >> tar;
	    cnt++;
	  }
	  is.close();
	  return tot_error/cnt;
	}

# Unsupervised Neural Networks
## Kohonen Neural Network
### Backgrounds
Kohonen Neural Networks or Self Organizing Map (SOM) are related to Feedforward Neural Networks which is discussed later on. The library offers several ways to train SOM. 

A SOM can be trained with two different types of functions that determine the similarity between the input vector Vi and the Best Matching Unit (BMU) Wv (or weight vector of a neuron). One is the inner-product between the two vectors, the other is by measuring the distance between these to vectors. The difference is a little subtle but essentially the dot-product computes similarity between two vectors and the distance between two vectors is a measure of difference.

The library also contains two different functions to update the weights of the BMU and its neighbours. The first one is where the degree to which the weights of a neuron in the neighbourhood of a BMU are updated decreases linearly as the Euclidian distance between a neuron and the BMU increases. The second approach to update the weights of a BMU and it's neighbours is by using a mexican hat function to determine the degree to which the these weigths are updated.

Lastly LibNeuralNetwork also provides the possibility to define a torodial grid where opposite edges are connected.

### Example

Follows shortly..
