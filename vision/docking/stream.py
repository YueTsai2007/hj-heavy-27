"""Live camera reader with a single latest-frame slot. No command output."""
import threading,time,cv2 as cv
from run import StationTracker
class Latest:
    def __init__(self,cap):
        self.cap=cap
        self.cv=threading.Condition()
        self.frame=None
        self.done=False
        self.dropped=0
    def read(self):
        try:
            while not self.done:
                ok,frame=self.cap.read()
                if not ok:break
                with self.cv:
                    if self.frame is not None:self.dropped+=1
                    self.frame=(time.monotonic(),frame)
                    self.cv.notify()
        finally:
            with self.cv:
                self.done=True
                self.cv.notify_all()
    def pop(self):
        with self.cv:
            self.cv.wait_for(lambda:self.frame is not None or self.done)
            r=self.frame
            self.frame=None
            return r
def track(camera=0,mode='balanced',calibration=None):
    cap=cv.VideoCapture(camera)
    if not cap.isOpened():raise ValueError(camera)
    source=Latest(cap)
    tracker=StationTracker((int(cap.get(3)),int(cap.get(4))),cap.get(5) or 30,camera=calibration,mode=mode)
    worker=threading.Thread(target=source.read,daemon=True)
    worker.start()
    try:
        while True:
            item=source.pop()
            if item is None:break
            t,frame=item
            result=tracker.step(frame,timestamp=t)
            result.update(captured_at=t,dropped=source.dropped,frame_age_ms=(time.monotonic()-t)*1000)
            yield result
    finally:
        source.done=True
        worker.join(timeout=2)
        cap.release()
