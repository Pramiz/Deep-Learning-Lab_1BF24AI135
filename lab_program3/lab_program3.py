from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from common import *
print('LAB PROGRAM 3 | Residual CNN, transfer learning and Grad-CAM',flush=True)
tf,K,L=tf_setup();(x,y),(xt,yt)=K.datasets.cifar10.load_data(); data=splits(x.astype('float32')/255,y.ravel(),xt.astype('float32')/255,yt.ravel(),n=2400,v=400,t=500)

def cnn(residual=False,bn=False,aug=False):
    K.utils.set_random_seed(SEED); inp=K.Input((32,32,3)); z=inp
    if aug:z=L.RandomFlip('horizontal',seed=SEED)(z);z=L.RandomTranslation(.08,.08,seed=SEED)(z)
    z=L.Conv2D(32,3,padding='same',activation='relu')(z)
    a=L.Conv2D(32,3,padding='same',use_bias=not bn)(z)
    if bn:a=L.BatchNormalization()(a)
    a=L.Activation('relu')(a);a=L.Conv2D(32,3,padding='same',use_bias=not bn)(a)
    if bn:a=L.BatchNormalization()(a)
    z=L.Activation('relu')(L.Add()([a,z]) if residual else a)
    z=L.MaxPooling2D()(z);z=L.Conv2D(64,3,padding='same',activation='relu',name='last_conv')(z);z=L.GlobalAveragePooling2D()(z)
    return K.Model(inp,L.Dense(10,activation='softmax')(z))
results={}; cnn_rows=[]
for name,args in [('Plain',{}),('Residual',{'residual':True}),('Residual + BN',{'residual':True,'bn':True}),('Residual + BN + augmentation',{'residual':True,'bn':True,'aug':True})]:
    model=cnn(**args);h,acc=train_eval(tf,model,K.optimizers.Adam(.001),data,epochs=6);results[name]=acc;cnn_rows.append({'Model':name,'Parameters':model.count_params(),'Test accuracy':acc})
report_table('Plain and residual CNN comparison',cnn_rows)
compare_plot(HERE,results,'residual_comparison.png')
# Grad-CAM and activation maps on a held-out image using the final trained CNN.
img=data[4][0:1]; grad_model=K.Model(model.input,[model.get_layer('last_conv').output,model.output]);
with tf.GradientTape() as tape:
    maps,pred=grad_model(img,training=False); cls=int(tf.argmax(pred[0])); score=pred[:,cls]
grads=tape.gradient(score,maps); weights=tf.reduce_mean(grads,axis=(1,2)); cam=tf.nn.relu(tf.reduce_sum(maps[0]*weights[0],axis=-1));cam=cam/(tf.reduce_max(cam)+1e-8);cam=tf.image.resize(cam[...,None],(32,32)).numpy().squeeze()
classes=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck'];report_table('Grad-CAM held-out prediction',[{'Actual':classes[int(data[5][0])],'Predicted':classes[cls],'Confidence':float(pred[0,cls])}])
fig,ax=plt.subplots(1,3,figsize=(9,3));ax[0].imshow(img[0]);ax[0].set_title('Original');ax[1].imshow(cam,cmap='jet');ax[1].set_title('Grad-CAM');ax[2].imshow(img[0]);ax[2].imshow(cam,cmap='jet',alpha=.45);ax[2].set_title('Overlay: '+classes[cls]);
for a in ax:a.axis('off')
savefig(HERE,'grad_cam.png');fig,axes=plt.subplots(2,4,figsize=(8,4))
for i,a in enumerate(axes.flat):a.imshow(maps[0,:,:,i],cmap='viridis');a.set_title(f'Filter {i+1}');a.axis('off')
savefig(HERE,'feature_maps.png')
# Compare two branches initialized from the exact same frozen-feature checkpoint.
base=K.applications.MobileNetV2(input_shape=(96,96,3),include_top=False,weights='imagenet');base.trainable=False
inp=K.Input((32,32,3));z=L.Resizing(96,96)(inp);z=L.Rescaling(2,offset=-1)(z);z=base(z,training=False);z=L.GlobalAveragePooling2D()(z); transfer=K.Model(inp,L.Dense(10,activation='softmax')(z))
_,acc=train_eval(tf,transfer,K.optimizers.Adam(.001),data,epochs=3);checkpoint=transfer.get_weights(); report_table('Frozen warmup',[{'Test accuracy':acc}])
transfer_results={}; transfer_rows=[]
for name in ['Frozen features','Partial fine-tuning']:
    transfer.set_weights(checkpoint);base.trainable=name=='Partial fine-tuning'
    if base.trainable:
        for l in base.layers[:-20]:l.trainable=False
        for l in base.layers:
            if isinstance(l,L.BatchNormalization):l.trainable=False
    _,acc=train_eval(tf,transfer,K.optimizers.Adam(.0001),data,epochs=3);trainable=sum(np.prod(w.shape) for w in transfer.trainable_weights);transfer_results[name]=acc; transfer_rows.append({'Transfer strategy':name,'Trainable parameters':int(trainable),'Test accuracy':acc})
report_table('MobileNetV2 transfer learning',transfer_rows)
compare_plot(HERE,transfer_results,'transfer_learning.png')
