from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import *

print('LAB PROGRAM 1 | Gradient descent, MLPs and regularization',flush=True)
x=np.array([0.,1.,2.,3.,4.,5.]); y=2*x+1; X=np.c_[x,np.ones(len(x))]
gd_rows=[]
plt.figure(figsize=(7,4))
for name,b in [('Batch',6),('Stochastic',1),('Mini-batch',2)]:
    w=np.zeros(2); losses=[]; rng=np.random.default_rng(SEED)
    for epoch in range(80):
        for ids in np.array_split(rng.permutation(len(X)),len(X)//b):
            w-=.025*2*X[ids].T@(X[ids]@w-y[ids])/len(ids)
        losses.append(np.mean((X@w-y)**2))
    gd_rows.append({'Method':name,'Slope':w[0],'Intercept':w[1],'MSE':losses[-1]})
    plt.semilogy(losses,label=name)
report_table('Gradient descent convergence',gd_rows)
plt.xlabel('Epoch'); plt.ylabel('MSE'); plt.legend(); plt.title('Three gradient descent strategies'); savefig(HERE,'gradient_descent.png')
tf,K,L=tf_setup(); (x,y),(xt,yt)=K.datasets.fashion_mnist.load_data()
data=splits(x.astype('float32')[...,None]/255,y,xt.astype('float32')[...,None]/255,yt,n=1600,v=400,t=500)

def mlp(drop=0,l2=0,augment=False,residual=False):
    K.utils.set_random_seed(SEED); inp=K.Input((28,28,1)); z=inp
    if augment: z=L.RandomTranslation(.08,.08,seed=SEED)(z)
    reg=K.regularizers.l2(l2) if l2 else None
    z=L.Flatten()(z); z=L.Dense(128,activation='relu',kernel_regularizer=reg)(z)
    a=L.Dense(128,activation='relu',kernel_regularizer=reg)(z); a=L.Dense(128,kernel_regularizer=reg)(a)
    z=L.Activation('relu')(L.Add()([z,a]) if residual else a)
    if drop:z=L.Dropout(drop,seed=SEED)(z)
    return K.Model(inp,L.Dense(10,activation='softmax')(z))
results={}; histories={}; optimizer_rows=[]
for opt in ['SGD momentum','Nesterov','Adam','RMSprop']:
    for scheduled in [False,True]:
        lr=.01 if opt in ['SGD momentum','Nesterov'] else .001
        rate=K.optimizers.schedules.ExponentialDecay(lr,50,.8,staircase=True) if scheduled else lr
        optimizer={'SGD momentum':lambda:K.optimizers.SGD(rate,momentum=.9),'Nesterov':lambda:K.optimizers.SGD(rate,momentum=.9,nesterov=True),'Adam':lambda:K.optimizers.Adam(rate),'RMSprop':lambda:K.optimizers.RMSprop(rate)}[opt]()
        name=opt+(' scheduled' if scheduled else ' constant'); h,acc=train_eval(tf,mlp(),optimizer,data,epochs=6); results[name]=acc; optimizer_rows.append({'Optimizer':opt,'LR schedule':'Exponential decay' if scheduled else 'Constant','Test accuracy':acc})
report_table('Optimizer and learning-rate comparison',optimizer_rows)
compare_plot(HERE,results,'optimizers.png')
# Smaller training set deliberately probes overfitting. Same split and epoch budget for all variants.
small=(data[0][:400],data[1][:400],*data[2:]); results={}; reg_rows=[]
for name,kwargs in [('Plain',{}),('Dropout',{'drop':.35}),('L2',{'l2':.001}),('Augmentation',{'augment':True}),('Early stopping',{}),('Residual',{'residual':True})]:
    callbacks=[K.callbacks.EarlyStopping(monitor='val_loss',patience=2,restore_best_weights=True)] if name=='Early stopping' else []
    h,acc=train_eval(tf,mlp(**kwargs),K.optimizers.Adam(.001),small,epochs=18,callbacks=callbacks); histories[name]=h;results[name]=acc
    reg_rows.append({'Variant':name,'Epochs':len(h['loss']),'Train accuracy':h['accuracy'][-1],'Validation accuracy':h['val_accuracy'][-1],'Test accuracy':acc})
report_table('Regularization and residual MLP',reg_rows)
compare_plot(HERE,results,'regularization.png'); plt.figure(figsize=(9,4))
for name,h in histories.items(): plt.plot(h['val_loss'],label=name)
plt.plot(histories['Plain']['loss'],'k--',label='Plain training loss');plt.xlabel('Epoch');plt.ylabel('Loss');plt.title('Overfitting and regularization');plt.legend(fontsize=8);savefig(HERE,'overfitting.png')
