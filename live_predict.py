import os
import sys
import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
import warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

from tensorflow.keras.models import load_model

EMOTIONS = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']

def record_audio(duration=5, fs=22050):
    print(f"\nRecording for {duration} seconds... Speak now!")
    audio_data = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()  # Wait until recording is finished
    print("Recording finished.")
    
    temp_wav = "temp_recording.wav"
    sf.write(temp_wav, audio_data, fs)
    return temp_wav

def extract_mel_spectrogram(file_path, sr=22050, n_mels=128, max_len=130):
    try:
        y, sr = librosa.load(file_path, sr=sr)
        y, _ = librosa.effects.trim(y)
        
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        if mel_spec_db.shape[1] < max_len:
            pad_width = max_len - mel_spec_db.shape[1]
            mel_spec_db = np.pad(mel_spec_db, pad_width=((0,0), (0, pad_width)), mode='constant')
        else:
            mel_spec_db = mel_spec_db[:, :max_len]
            
        return mel_spec_db
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None

def main():
    model_path = os.path.join("results", "audio_model.keras")
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}.")
        print("Please ensure the training script has finished running and saved the model.")
        sys.exit(1)
        
    print("Loading emotion recognition model...")
    model = load_model(model_path)
    print("Model loaded successfully!")
    
    # Record audio
    temp_wav = record_audio(duration=5)
    
    print("\nProcessing audio...")
    mel_spec = extract_mel_spectrogram(temp_wav)
    if mel_spec is None:
        sys.exit(1)
        
    # Format for the CNN (add batch and channel dimensions)
    X = np.expand_dims(mel_spec, axis=0) # Batch size 1
    X = np.expand_dims(X, axis=-1)       # Channel dimension
    
    print("Predicting emotion...")
    preds = model.predict(X, verbose=0)[0]
    
    print("\n" + "="*30)
    print("     EMOTION DETECTED     ")
    print("="*30)
    
    # Sort emotions by probability
    emotion_probs = list(zip(EMOTIONS, preds))
    emotion_probs.sort(key=lambda x: x[1], reverse=True)
    
    for emotion, prob in emotion_probs:
        print(f"{emotion.rjust(10)}: {prob*100:5.2f}%")
        
    print("="*30)
    
    # Cleanup
    if os.path.exists(temp_wav):
        os.remove(temp_wav)

if __name__ == "__main__":
    main()
