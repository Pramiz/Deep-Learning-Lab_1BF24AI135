from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from common import *
print('LAB PROGRAM 5 | NumPy RNN, BPTT, gradient verification and spoken digits',flush=True)
rng=np.random.default_rng(SEED); X=rng.normal(size=(6,3)); target=1
p={'Wx':rng.normal(0,.2,(4,3)),'Wh':rng.normal(0,.2,(4,4)),'b':np.zeros(4),'Wy':rng.normal(0,.2,(2,4)),'c':np.zeros(2)}

def forward(x,p,y):
    hs=[np.zeros(4)]
    for xt in x:hs.append(np.tanh(p['Wx']@xt+p['Wh']@hs[-1]+p['b']))
    logits=p['Wy']@hs[-1]+p['c'];probs=np.exp(logits-logits.max());probs/=probs.sum();return -np.log(probs[y]),probs,np.array(hs)

def bptt(x,p,y):
    loss,probs,hs=forward(x,p,y); d=probs.copy();d[y]-=1;g={k:np.zeros_like(v) for k,v in p.items()};g['Wy']=np.outer(d,hs[-1]);g['c']=d;dh=p['Wy'].T@d
    for t in reversed(range(len(x))):
        da=dh*(1-hs[t+1]**2);g['Wx']+=np.outer(da,x[t]);g['Wh']+=np.outer(da,hs[t]);g['b']+=da;dh=p['Wh'].T@da
    return g

g=bptt(X,p,target);eps=1e-5; gradient_rows=[]
for name,w in p.items():
    numeric=np.zeros_like(w)
    for idx in np.ndindex(w.shape):
        orig=w[idx];w[idx]=orig+eps;plus=forward(X,p,target)[0];w[idx]=orig-eps;minus=forward(X,p,target)[0];w[idx]=orig;numeric[idx]=(plus-minus)/(2*eps)
    err=np.max(np.abs(numeric-g[name]));gradient_rows.append({'Parameter':name,'Maximum absolute error':err,'Verified':bool(err<1e-6)});assert err<1e-6
report_table('Numerical BPTT gradient check',gradient_rows)
plt.figure(figsize=(7,4));plt.plot(forward(X,p,target)[2],marker='o');plt.xlabel('Time step');plt.ylabel('Hidden state');plt.title('NumPy RNN hidden-state evolution');savefig(HERE,'hidden_states.png')
# Prepare MFCC sequences from Free Spoken Digit Dataset; split by speaker to avoid leakage.
import urllib.request,zipfile,io,librosa
from sklearn.preprocessing import StandardScaler
url='https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/heads/master'
cache=HERE.parent/'.data';cache.mkdir(exist_ok=True);mf=cache/'fsdd_mfcc.npz'
if mf.exists():
    d=np.load(mf); feats=d['x'];labels=d['y'];speakers=d['speakers']
else:
    archive=cache/'fsdd.zip'
    if not archive.exists():urllib.request.urlretrieve(url,archive)
    feats=[];labels=[];speakers=[]
    with zipfile.ZipFile(archive) as z:
        for path in sorted(z.namelist()):
            if '/recordings/' not in path or not path.endswith('.wav'):continue
            digit,speaker,rep=Path(path).stem.split('_');
            if int(rep)>=20:continue
            audio,sr=librosa.load(io.BytesIO(z.read(path)),sr=8000);m=librosa.feature.mfcc(y=audio,sr=sr,n_mfcc=13,n_fft=256,hop_length=80).T
            fixed=np.zeros((80,13),dtype=np.float32);fixed[:min(len(m),80)]=m[:80];feats.append(fixed);labels.append(int(digit));speakers.append(speaker)
    feats=np.array(feats);labels=np.array(labels);speakers=np.array(speakers);np.savez_compressed(mf,x=feats,y=labels,speakers=speakers)
unique=sorted(set(speakers));test=speakers==unique[-1];val=speakers==unique[-2];train=~(test|val);report_table('Speaker-disjoint MFCC splits',[{'Split':'Train','Speakers':', '.join(unique[:-2]),'Examples':int(train.sum())},{'Split':'Validation','Speakers':unique[-2],'Examples':int(val.sum())},{'Split':'Test','Speakers':unique[-1],'Examples':int(test.sum())}])
# Preserve all-zero padding after normalization; statistics use training frames only.
mask=np.any(feats!=0,axis=-1);scaler=StandardScaler().fit(feats[train][mask[train]]);feats[mask]=scaler.transform(feats[mask]);data=(feats[train],labels[train],feats[val],labels[val],feats[test],labels[test])
tf,K,L=tf_setup(); model=K.Sequential([K.Input((80,13)),L.Masking(mask_value=0.),L.SimpleRNN(64),L.Dense(10,activation='softmax')]);h,acc=train_eval(tf,model,K.optimizers.Adam(.001),data,epochs=15);report_table('Spoken digit RNN evaluation',[{'MFCC sequence shape':str(feats.shape),'Parameters':model.count_params(),'Test accuracy':acc}])
plt.figure(figsize=(7,4));plt.plot(h['accuracy'],label='train');plt.plot(h['val_accuracy'],label='validation');plt.xlabel('Epoch');plt.ylabel('Accuracy');plt.legend();savefig(HERE,'spoken_digit_accuracy.png')
plt.figure(figsize=(8,4));plt.imshow(feats[np.flatnonzero(test)[0]].T,aspect='auto',origin='lower',cmap='coolwarm');plt.xlabel('Frame');plt.ylabel('MFCC coefficient');plt.colorbar();savefig(HERE,'mfcc.png')
