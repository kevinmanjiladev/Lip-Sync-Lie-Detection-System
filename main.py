import cv2, time, threading, requests
import speech_recognition as sr
from detector import get_lip_openness

recognizer = sr.Recognizer()
lip_scores = []
heard_text = ""
lock = threading.Lock()

def ask_ollama(lip_avg, text):
    prompt = (
        f"A person said: '{text}'. "
        f"Their average lip openness score was {lip_avg:.3f} on a 0.0 to 1.0 scale. "
        f"0.0 means mouth was completely closed. 1.0 means wide open. "
        f"Normal speech requires a score above 0.3. "
        f"Scores below 0.15 mean the mouth was nearly or completely closed the entire time — "
        f"this strongly indicates the voice was external or the person was not speaking. "
        f"Word count spoken: {len(text.split())}. "
        f"If lip_avg is below 0.15, you MUST reply LIE. "
        f"If lip_avg is between 0.15 and 0.3, lean towards LIE unless words were very few and simple. "
        f"Reply with TRUTH or LIE followed by one short reason."
    )
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "llama3.2", "prompt": prompt, "stream": False},
            timeout=60
        )
        response.raise_for_status()
        return response.json()["response"]
    except requests.exceptions.Timeout:
        return "Error: Ollama took too long."
    except requests.exceptions.ConnectionError:
        return "Error: Cannot reach Ollama. Make sure it is running."
    except Exception as e:
        return f"Error: {str(e)}"

def listen_microphone():
    global heard_text
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)
        while True:
            try:
                audio = recognizer.listen(source, timeout=4)
                text = recognizer.recognize_google(audio)
                with lock:
                    heard_text = text
                print(f"Heard: {text}")
            except:
                pass

threading.Thread(target=listen_microphone, daemon=True).start()

cap = cv2.VideoCapture(0)
last_check = time.time()
print("Lie Detector running! Start talking. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    score = get_lip_openness(frame)
    # Only keep frames where mouth showed meaningful movement
    # This filters out idle/resting frames that drag the average to zero
    if score is not None and score > 0.05:
        lip_scores.append(score)

    if time.time() - last_check > 5:
        with lock:
            current_text = heard_text
            heard_text = ""

        if current_text:
            if len(lip_scores) == 0:
                # No frames passed the noise floor = mouth never opened
                avg = 0.0
            else:
                avg = sum(lip_scores) / len(lip_scores)

            print(f"Lip average: {avg:.3f}  (active frames: {len(lip_scores)})")

            if avg < 0.15:
                print(f"\n VERDICT: LIE -- Lip movement near zero ({avg:.3f}). Mouth was closed.\n")
            else:
                print("Thinking... (asking Ollama AI)")
                verdict = ask_ollama(avg, current_text)
                print(f"\n VERDICT: {verdict}\n")

            print("Listening again... speak your next sentence!\n")

        lip_scores.clear()
        last_check = time.time()

    cv2.putText(frame, "Lie Detector - Press Q to quit",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Lie Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()