import os
import time
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SEED = 42

def savefig(folder, name):
    folder = Path(folder) / 'images'
    folder.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(folder / name, dpi=120, bbox_inches='tight')
    plt.close()
    try:
        from IPython import get_ipython
        from IPython.display import display, Image
        if get_ipython() is not None:
            display(Image(filename=str(folder / name)))
    except ImportError:
        pass

def tf_setup():
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    return tf, tf.keras, tf.keras.layers

def splits(x,y,xt,yt,n=2000,v=400,t=400):
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(len(x)); test = rng.permutation(len(xt))[:t]
    return x[ids[:n]],y[ids[:n]],x[ids[n:n+v]],y[ids[n:n+v]],xt[test],yt[test]

def tfdata(tf,x,y,train=False,batch=64):
    ds=tf.data.Dataset.from_tensor_slices((x,y))
    if train: ds=ds.shuffle(len(x),seed=SEED,reshuffle_each_iteration=True)
    opts=tf.data.Options(); opts.threading.private_threadpool_size=2
    return ds.batch(batch).with_options(opts)

def train_eval(tf,model,optimizer,data,epochs=5,callbacks=()):
    x,y,xv,yv,xt,yt=data
    model.compile(optimizer=optimizer,loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    start=time.perf_counter()
    h=model.fit(tfdata(tf,x,y,True),validation_data=tfdata(tf,xv,yv),epochs=epochs,verbose=0,callbacks=list(callbacks))
    model.lab_training_seconds=time.perf_counter()-start
    loss,acc=model.evaluate(tfdata(tf,xt,yt),verbose=0)
    return h.history, float(acc)

def compare_plot(folder, results, name='comparison.png'):
    plt.figure(figsize=(9,4)); labels=list(results); vals=list(results.values())
    plt.barh(labels,vals,color='#3878ad'); plt.xlim(0,1); plt.xlabel('Held-out test accuracy'); plt.title('Model comparison')
    for i,v in enumerate(vals): plt.text(min(v+.012,.92),i,f'{v:.3f}',va='center')
    savefig(folder,name)

def report_table(title, rows):
    """Display computed results as a native table in Jupyter, or aligned text in a terminal."""
    import pandas as pd
    table = pd.DataFrame(rows)
    try:
        from IPython import get_ipython
        from IPython.display import display, Markdown
        if get_ipython() is not None:
            display(Markdown("**" + title + "**"))
            display(table)
            return table
    except ImportError:
        pass
    print("\n" + title)
    print(table.to_string(index=False))
    return table
