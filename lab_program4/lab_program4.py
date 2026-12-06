from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from common import *
from datasets import load_dataset
print('LAB PROGRAM 4 | AG News multi-kernel CNN and gated-convolution ablation',flush=True)
tf,K,L=tf_setup();dataset=load_dataset('fancyzhx/ag_news'); train=dataset['train'].shuffle(seed=SEED).select(range(6000)); test=dataset['test'].shuffle(seed=SEED).select(range(1000))
texts=np.array(train['text'],dtype=str); labels=np.array(train['label']); testtext=np.array(test['text'],dtype=str); testlabels=np.array(test['label']);
vectorizer=L.TextVectorization(max_tokens=12000,output_sequence_length=80);vectorizer.adapt(texts[:5000]);data=(vectorizer(texts[:5000]).numpy(),labels[:5000],vectorizer(texts[5000:]).numpy(),labels[5000:],vectorizer(testtext).numpy(),testlabels)

def make(mode):
    K.utils.set_random_seed(SEED); inp=K.Input((80,),dtype='int32');emb=L.Embedding(12000,64)(inp)
    if mode=='mean':
        # Exclude padding tokens from the average.
        z=L.Embedding(12000,64,mask_zero=True)(inp);z=L.GlobalAveragePooling1D()(z)
    else:
        branches=[]
        for size in [3,4,5]:
            a=L.Conv1D(48,size,activation='relu',padding='same')(emb)
            if mode=='gated':a=L.Multiply()([a,L.Conv1D(48,size,activation='sigmoid',padding='same')(emb)])
            branches.append(L.GlobalMaxPooling1D()(a))
        z=L.Concatenate()(branches)
    z=L.Dropout(.2,seed=SEED)(z);return K.Model(inp,L.Dense(4,activation='softmax')(z))
results={}; ablation_rows=[]
for name,mode in [('Mean embedding baseline','mean'),('Multi-kernel CNN (no gate)','cnn'),('Multi-kernel CNN + gate','gated')]:
    model=make(mode);h,acc=train_eval(tf,model,K.optimizers.Adam(.001),data,epochs=6);results[name]=acc;ablation_rows.append({'Model':name,'Parameters':model.count_params(),'Validation accuracy':h['val_accuracy'][-1],'Test accuracy':acc})
report_table('AG News model comparison',ablation_rows)
report_table('Gated extension ablation',[{'Change in test accuracy (percentage points)':100*(results['Multi-kernel CNN + gate']-results['Multi-kernel CNN (no gate)'])}]);compare_plot(HERE,results,'ablation.png')
