from pathlib import Path
import sys,time
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from common import *
print('LAB PROGRAM 6 | RNN, LSTM, GRU, gradient clipping and masked sentiment',flush=True)
tf,K,L=tf_setup();rng=np.random.default_rng(SEED)
# Delayed-bit task: predict the first bit after 39 distractor steps.
def memory(n):
    y=rng.integers(0,2,n);x=rng.normal(0,.12,(n,40,1)).astype('float32');x[:,0,0]=2*y-1;return x,y
x,y=memory(2000);xv,yv=memory(400);xt,yt=memory(400);data=(x,y,xv,yv,xt,yt);results={}; memory_rows=[]
for name,layer in [('SimpleRNN',L.SimpleRNN),('LSTM',L.LSTM),('GRU',L.GRU)]:
    K.utils.set_random_seed(SEED);model=K.Sequential([K.Input((40,1)),layer(32),L.Dense(2,activation='softmax')]);start=time.perf_counter();h,acc=train_eval(tf,model,K.optimizers.Adam(.003),data,epochs=10);elapsed=model.lab_training_seconds;results[name]=acc;memory_rows.append({'Model':name,'Test accuracy':acc,'Parameters':model.count_params(),'Training time (s)':elapsed})
report_table('Synthetic memory task',memory_rows)
compare_plot(HERE,results,'memory_comparison.png')
# Linear recurrence shows repeated multiplication of gradients exactly.
# Clipping caps the global norm; it does not repair a vanishing gradient.
gradient_rows=[]
plt.figure(figsize=(7,4))
for factor in [.5,1.,1.5]:
    norms=[]
    for steps in range(1,41):
        w=tf.Variable(1.,dtype=tf.float64)
        with tf.GradientTape() as tape:
            h=w
            for _ in range(steps):h=factor*h
        g=tape.gradient(h,w);norms.append(float(tf.abs(g)))
    gradient_rows.append({'Recurrent multiplier':factor,'Gradient at step 40':norms[-1]});plt.semilogy(range(1,41),norms,label=f'factor={factor}')
raw=tf.constant([120.,-90.]); clipped,norm=tf.clip_by_global_norm([raw],5.);report_table('Gradient behavior',gradient_rows);report_table('Global norm clipping',[{'Before':float(norm),'After':float(tf.linalg.global_norm(clipped))}]);plt.xlabel('Time steps');plt.ylabel('Gradient norm (log scale)');plt.legend();savefig(HERE,'gradient_behavior.png')
# Compare clipped and unclipped SGD on the same unstable recurrence objective.
clipping_rows=[]
for clip in [False,True]:
    w=tf.Variable(1.2);opt=K.optimizers.SGD(.1,global_clipnorm=1. if clip else None)
    loss_values=[]
    for _ in range(8):
        with tf.GradientTape() as tape: loss=(w**30-1.)**2
        g=tape.gradient(loss,w);loss_values.append(float(loss));
        if not np.isfinite(float(loss)):break
        opt.apply_gradients([(g,w)])
    clipping_rows.extend({'Clipping':'Enabled' if clip else 'Disabled','Step':i+1,'Loss':v} for i,v in enumerate(loss_values))
report_table('Optimization loss trajectory',clipping_rows)
(x,y),(xt,yt)=K.datasets.imdb.load_data(num_words=8000);data=splits(K.utils.pad_sequences(x,maxlen=100,padding='post',truncating='post'),y,K.utils.pad_sequences(xt,maxlen=100,padding='post',truncating='post'),yt,n=2500,v=500,t=600);results={}; sentiment_rows=[]
for mode in ['Single GRU','Stacked GRU','Bidirectional GRU']:
    K.utils.set_random_seed(SEED);inp=K.Input((100,),dtype='int32');z=L.Embedding(8000,48,mask_zero=True)(inp)
    if mode=='Stacked GRU':z=L.GRU(32,return_sequences=True)(z);z=L.GRU(32)(z)
    elif mode=='Bidirectional GRU':z=L.Bidirectional(L.GRU(32))(z)
    else:z=L.GRU(32)(z)
    model=K.Model(inp,L.Dense(2,activation='softmax')(z));start=time.perf_counter();h,acc=train_eval(tf,model,K.optimizers.Adam(.001,global_clipnorm=1.),data,epochs=5);elapsed=model.lab_training_seconds;results[mode]=acc;sentiment_rows.append({'Architecture':mode,'Test accuracy':acc,'Parameters':model.count_params(),'Training time (s)':elapsed})
report_table('Masked IMDB sentiment models',sentiment_rows)
compare_plot(HERE,results,'sentiment_comparison.png')
