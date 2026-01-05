import pyttsx3
import queue
import threading

engine = pyttsx3.init()
engine.setProperty("rate", 160)

q = queue.Queue()

def worker():
    while True:
        text = q.get()
        engine.say(text)
        engine.runAndWait()

t = threading.Thread(target=worker, daemon=True)
t.start()

def speak(text):
    if not q.empty():
        return
    q.put(text)
