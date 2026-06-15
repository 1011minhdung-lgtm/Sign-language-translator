# Real-Time Bidirectional Sign Language Translation System (Dual-Window Edition)

This repository contains an advanced, real-time American Sign Language (ASL) and communication system designed to bridge the gap between Deaf individuals and hearing individuals[cite: 5]. Utilizing a heuristic-based landmark topology via MediaPipe and OpenCV, the system runs a low-latency, cross-platform dual-interface workflow[cite: 5].

---

## 1. Prerequisites
Before running the application, ensure your development environment satisfies the following conditions:

*   **Python:** Version `3.8` to `3.11` (Recommended).
*   **Hardware:** 
    *   A functional built-in or external **Webcam** (for gesture capture)[cite: 5].
    *   A functional **Microphone** (required for the Speaker's Speech-to-Text conversion)[cite: 5].
*   **System Libraries:** For Speech Recognition to capture audio smoothly, your OS may require underlying sound architecture development files (such as `portaudio` for Linux/macOS users).

---

## 2. Installation

1. Clone or download this project directory to your local machine.
2. Open your terminal or command prompt inside the project folder.
3. Install the core computer vision packages along with the voice synthesis (TTS) and voice recognition (STT) dependencies by running[cite: 5]:
```bash
   pip install opencv-python mediapipe numpy pyttsx3 SpeechRecognition

```

*Note: If `SpeechRecognition` complains about missing audio backends during runtime, you may also need to install `pyaudio` (`pip install pyaudio`).*

---

## 3. How to Run & Interface Guide

Execute the script from your terminal:

```bash
python test0.py

```

Upon successful initialization, the application will spin up **two distinct, interactive windows** tailored for bidirectional conversation:

### Window 1: "Deaf Interface"

This window displays the webcam feed overlayed with custom UI components showing current classifications, real-time gesture status, and sentence builders.

**Controls & Shortcuts (Focus must be on the window):**

* **`[X]`** — Cycle through tracking modes: **Alphabet**, **Words**, or **Numbers** (Supports dual-hand tracking up to 2 hands).


* **`[SPACE]`** — Commit the current stabilized gesture text into the active sentence buffer.


* **`[BACKSPACE]`** — Delete the last added word from your current sentence.


* **`[C]`** — Instantly clear the entire sentence structure.


* **`[P]`** — Toggle the **Quick Phrases** overlay panel.


* **`[0] - [9]`** — When the phrase panel is open, pressing a number hotkey instantly inserts a predefined context phrase (e.g., `5` inserts *"Help me"*, `9` inserts *"I need doctor"*).


* **`[T]`** — **Send & Speak**: Finalizes your sentence, pushes it directly onto the Speaker's UI window, and translates text-to-speech out loud using the audio system engine.



### Window 2: "Speaker Interface"

An text-heavy auxiliary dashboard running a custom animated wave renderer designed specifically for the hearing participant.

**Controls & Shortcuts:**

* **`[R]`** — Toggle **Microphone Monitoring** (ON/OFF). When active, the system listens to voice input via Google Speech Recognition API and displays text directly onto the Deaf interface.


* **`[K]`** — Toggle **Manual Typing Mode**. Useful if the room is too noisy for STT.


* **`[ENTER]`** — Send the text you typed manually over to the Deaf user's terminal window.



### ❌ General Controls

* **`[Q]`** or **`[ESC]`** — Gracefully stops all background sub-threads (STT/TTS engines), releases camera assets, and closes both window frames.
