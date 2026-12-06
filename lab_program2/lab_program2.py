from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from common import *
print('LAB PROGRAM 2 | Hugging Face, convolution, pooling and CIFAR-10 CNN',flush=True)

def conv2d(x,k,stride=1,padding=0):
    x=np.pad(x,padding); kh,kw=k.shape
    return np.array([[np.sum(x[i:i+kh,j:j+kw]*k) for j in range(0,x.shape[1]-kw+1,stride)] for i in range(0,x.shape[0]-kh+1,stride)])

def maxpool(x,size=2,stride=2):
    return np.array([[np.max(x[i:i+size,j:j+size]) for j in range(0,x.shape[1]-size+1,stride)] for i in range(0,x.shape[0]-size+1,stride)])
x=np.arange(1,26).reshape(5,5); k=np.array([[1,0,-1],[1,0,-1],[1,0,-1]])
fig,axes=plt.subplots(1,4,figsize=(11,3)); maps=[x,conv2d(x,k),conv2d(x,k,2,1),maxpool(x)]
for ax,m,title in zip(axes,maps,['Input','3x3, s=1, p=0','3x3, s=2, p=1','2x2 max-pool']):
    ax.imshow(m,cmap='viridis');ax.set_title(title,fontsize=9)
    for (i,j),val in np.ndenumerate(m):ax.text(j,i,str(val),ha='center',va='center',color='white',fontsize=7)
    print(title, m.shape,'\n',m)
print('2x2 kernel output shape:',conv2d(x,np.ones((2,2))).shape);savefig(HERE,'numpy_operations.png')
from datasets import load_dataset
from huggingface_hub import HfApi, ModelCard
api=HfApi(); info=api.model_info('distilbert/distilbert-base-uncased'); card=ModelCard.load(info.id)
print('Hub model:',info.id,'pipeline:',info.pipeline_tag,'license:',card.data.license,flush=True)
ds=load_dataset('fancyzhx/ag_news',split='train[:5]');print('Hub dataset columns:',ds.column_names,'sample label:',ds[0]['label'],flush=True)
tf,K,L=tf_setup();(x,y),(xt,yt)=K.datasets.cifar10.load_data();data=splits(x.astype('float32')/255,y.ravel(),xt.astype('float32')/255,yt.ravel(),n=3000,v=500,t=500)
model=K.Sequential([K.Input((32,32,3)),L.Conv2D(32,3,activation='relu',padding='same'),L.MaxPooling2D(),L.Conv2D(64,3,activation='relu'),L.MaxPooling2D(),L.Flatten(),L.Dense(64,activation='relu'),L.Dense(10,activation='softmax')])
h,acc=train_eval(tf,model,K.optimizers.Adam(.001),data,epochs=8);print(f'CNN parameters: {model.count_params():,}; test accuracy: {acc:.4f}',flush=True)
plt.figure(figsize=(7,4));plt.plot(h['accuracy'],label='Training');plt.plot(h['val_accuracy'],label='Validation');plt.xlabel('Epoch');plt.ylabel('Accuracy');plt.legend();savefig(HERE,'cnn_learning.png')
