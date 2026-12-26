import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from pathlib import Path
import cv2 as cv
import numpy as np
import csv
from ar_wordsearch.engine import Engine, project

root = Path('results')
cap = cv.VideoCapture(str(root/'simulation.mp4'))
frames = [cap.read()[1] for _ in range(64)]
cap.release()
e = Engine(Path('words.txt').read_text(encoding='utf-8-sig').split())
video = cv.VideoWriter(str(root/'camera_test.mp4'),cv.VideoWriter_fourcc(*'mp4v'),25,(1280,720))
raw = cv.VideoWriter(str(root/'camera_input.mp4'),cv.VideoWriter_fourcc(*'mp4v'),25,(1280,720))
rows, samples = [], []
for i in range(165):
    j = int(63-abs(63-i))
    j = max(0,j)
    frame = frames[j].copy()
    # Ground truth from the simulation camera, independent of the tracker.
    u = max(0,j-24)
    a,b = np.radians([18*np.sin(u/30), u*.38])
    x,y = np.float32([[-210,210,210,-210],[-210,-210,210,210]])
    z = 1+y*np.sin(a)/900
    y *= np.cos(a)
    q = np.float32([640+75*np.sin(u/25)+(x*np.cos(b)-y*np.sin(b))/z,
                    360+(x*np.sin(b)+y*np.cos(b))/z]).T.copy()
    H = cv.getPerspectiveTransform(np.float32([[0,0],[400,0],[400,400],[0,400]]),q)
    covered = 55<=i<110
    if covered:
        polygon = project([[80,160],[160,160],[160,200],[80,200]],H)
        cv.fillConvexPoly(frame,np.int32(np.round(polygon)),(68,54,39))
    raw.write(frame)
    out = e.process(frame)
    if i<10:
        continue
    assert e.state=='TRACK' and e.matches.get('CAMERA'), i
    # Compare rendered pixels with input before output compression.
    M = np.float64([[2,0,0],[0,2,-304],[0,0,1]]) @ np.linalg.inv(H)
    def crop(im):
        return cv.warpPerspective(im,M,(480,112))
    close = crop(out)
    diff = cv.absdiff(close,crop(frame)).max(axis=2)
    counts = [int((diff[32:80,k*80+12:k*80+68]>10).sum()) for k in range(6)]
    rows.append([i,*counts])
    label = '02   /   M + E COVERED' if covered else ('01   /   BEFORE' if i<55 else '03   /   RESTORED')
    panel = np.full((720,1280,3),(42,28,16),np.uint8)
    panel[:,:780] = out[:,250:1030]
    panel[:,780:784] = (165,204,76)
    def title(s,y,size,color=(248,248,248)):
        cv.putText(panel,s,(812,y),0,size,color,2,cv.LINE_AA)
    title('AR   /   WORD SEARCH',100,.69,(165,204,76))
    title('CAMERA',205,1.65)
    title(label,290,.8)
    panel[330:434,808:1254] = cv.resize(close,(446,104))
    title('Tracked word   /   6 cells',500,.72)
    title('Synthetic occlusion test',655,.62,(165,204,76))
    video.write(panel)
    if i in [34,80,134]:
        pic = np.full((148,510,3),(42,28,16),np.uint8)
        cv.putText(pic,label,(16,24),0,.55,(165,204,76),1,cv.LINE_AA)
        pic[30:142,15:495]=close
        samples.append(pic)
video.release()
raw.release()
cv.imwrite(str(root/'camera_comparison.png'),np.vstack(samples))
with open(root/'camera_pixels.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['frame','C','A1','M','E','R','A2'])
    w.writerows(rows)
for start,end in [(10,55),(55,110),(110,165)]:
    a=np.array([r[1:] for r in rows if start<=r[0]<end])
    print(start,end,a.min(0),a.max(0))
