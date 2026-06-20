import os,glob,cv2,numpy as np,random
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
random.seed(21);np.random.seed(21)
root='dataset'
classes=sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root,d))])

def prepare_im(im):
 h,w=im.shape[:2];sc=min(1,400/max(h,w))
 if sc<1: im=cv2.resize(im,(int(w*sc),int(h*sc)),interpolation=cv2.INTER_AREA)
 h,w=im.shape[:2];side=max(h,w);can=np.full((side,side,3),245,np.uint8);can[(side-h)//2:(side-h)//2+h,(side-w)//2:(side-w)//2+w]=im
 return cv2.resize(can,(64,64),interpolation=cv2.INTER_AREA),w/h

def myhog(gray):
 g=gray.astype(np.float32);gx=np.zeros_like(g);gy=np.zeros_like(g);gx[:,1:-1]=g[:,2:]-g[:,:-2];gy[1:-1,:]=g[2:,:]-g[:-2,:]
 mag=np.sqrt(gx*gx+gy*gy);ang=(np.degrees(np.arctan2(gy,gx))%180);bins=np.floor(ang/20).astype(np.int32)%9
 cells=np.zeros((8,8,9),np.float32)
 for cy in range(8):
  for cx in range(8):cells[cy,cx]=np.bincount(bins[cy*8:(cy+1)*8,cx*8:(cx+1)*8].reshape(-1),weights=mag[cy*8:(cy+1)*8,cx*8:(cx+1)*8].reshape(-1),minlength=9)
 o=[]
 for cy in range(7):
  for cx in range(7):
   v=cells[cy:cy+2,cx:cx+2].reshape(-1);v=v/np.sqrt((v*v).sum()+1e-6);v=np.minimum(v,.2);v=v/np.sqrt((v*v).sum()+1e-6);o.append(v)
 return np.concatenate(o)

def feat_im(im):
 im,ratio=prepare_im(im);gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);hog=myhog(gray);hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);hh=[]
 for c,bins,rng in [(0,18,[0,180]),(1,8,[0,256]),(2,8,[0,256])]:
  hist=cv2.calcHist([hsv],[c],None,[bins],rng).flatten();hist/=hist.sum()+1e-6;hh.append(hist)
 moments=np.r_[im.mean((0,1))/255,im.std((0,1))/255,gray.mean()/255,gray.std()/255,ratio]
 low=cv2.resize(gray,(16,16),interpolation=cv2.INTER_AREA).flatten()/255
 return np.r_[hog,*hh,moments,low].astype(np.float32)
def aug(im):
 h,w=im.shape[:2]; angle=random.uniform(-10,10); scale=random.uniform(.82,1.12)
 M=cv2.getRotationMatrix2D((w/2,h/2),angle,scale);M[:,2]+=np.array([random.uniform(-.05,.05)*w,random.uniform(-.05,.05)*h])
 o=cv2.warpAffine(im,M,(w,h),borderMode=cv2.BORDER_CONSTANT,borderValue=(245,245,245))
 o=cv2.convertScaleAbs(o,alpha=random.uniform(.7,1.3),beta=random.uniform(-25,25))
 return o
X=[];y=[]
for ci,c in enumerate(classes):
 for p in glob.glob(os.path.join(root,c,'*')):
  im=cv2.imread(p)
  for n in range(9):
   X.append(feat_im(im if n==0 else aug(im)));y.append(ci)
print('data',len(X))
X=np.array(X);y=np.array(y)
sc=StandardScaler().fit(X)
clf=LinearSVC(C=.0007,dual=True,max_iter=4000,tol=1e-3).fit(sc.transform(X),y)
W=clf.coef_/sc.scale_[None,:];b=clf.intercept_-np.sum(clf.coef_*sc.mean_[None,:]/sc.scale_[None,:],axis=1)
os.makedirs('/mnt/data/trained',exist_ok=True)
np.savez('trained/custom_hog_svm_aug.npz',W=W.astype(np.float32),b=b.astype(np.float32),classes=np.array(classes))
print('saved',W.shape,'train', (clf.predict(sc.transform(X))==y).mean())
