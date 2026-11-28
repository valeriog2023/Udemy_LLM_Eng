# Week 4 - Assessing the different LLM Models

What is the best model for the task at hand? We will look at two things in order:
 - base information of a model
 - benchmarks

## Basics

Some points to consider :
 - Open source or closed
 - Chat / reasoning / Hybrid
 - release data and knowledge cut off
 - parameters (usually bigger is better but nowadys we have good models with smaller parameter)
 - training tokens (how much data was used to train the model)
 - context window  
 - inference cost (API vs local computing)
 - extra training cost (if required)
 - Build cost if you want to use to build proucts with it
 - time to market (smaller/cheaper open source might need a longer time to market)
 - rate limits
 - speed
 - latency (mean time to the first token)
 - License

## Chinchilla Scaling Law
The idea is to get some trending (law) to scale models versus the training data..
It turns out it's kinda proportional..  so if you want to double the number of parametes you need to double the training data..

However, recently:
 - we have ways to compress models and make them work better with a smaller number of parameters
 - system now get better also using inference style techniches (rather than just training)

 So while this is still a good rule of thumb it's not super strict anymore (and probably even less in the future)

## Benchmarks
Not the final way to validate if a model is right but a good starting point.. it allows you to select some set of models for a deeper analysis.
Metrics:
 - GPQA (Google PHD Q&A): a set of questions at PHD level.<p>
   a Non phd human is expected to answer at 34% even with access to google and research time; a phd human is supposed to get up to 65%. 
 - MMLU-PRO: Lnaguage understanding
 - AIME: competitive Math puzzles
 - LiveCodeBench: Coding
 - MuSR: Reasoning. Logical deduction, such as analyzing murder mystery to identify suspects with motive/possiblity etc.. 
 - HLE: Super human level of intelligence   

 Of course there are problems like:
 - training data contamination (if the test questions in in the training data..)
 - too narrow in scope
 - hard to measure nuanced reasoning
 - saturation/overfitting (models could be overly trained to work against specific tests)
 - frontiers models might "realize" they are under evaluation and act differently than what it would happen in real life


## Conclusions
 
This week in the end is about:
- using dashboards to select a few models to start your project with (you can select dashboards that are similar for the task you need)
- create a set of metrics you can use to evaluate the results of the different models
- evaluate how the models perform


## Metrics

### Model Centric or Technical Metrics

Some examples of metrics:
- Loss functions (cross entrophy loss). the lower the loss the better.
- perplexity (similar to loss). a perplexity of 1 means your model is absolutely confident
- Accuracy/ Precision/Recall etc.. are metrics taken from the data science world

These are easy to calculate and you can train your model to optimize them

Different type of metrics are: 

### Business Centric Metric

Examples are:
 - Customer satisfaction
 - ROI

These are KPI focused toward the business objectives and have a more tangible impact. <p>
These are harder to evaluate and optimize (there is a lot of noise and possible other sources 
of error that you are not aware of).
