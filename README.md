# Emotion Recognizer

An advanced machine learning pipeline that detects human emotions from voice recordings. The system uses a deep neural network to analyze the frequency spectrum of audio files and live microphone recordings to classify emotions such as Happy, Sad, Angry, Fearful, Disgust, Surprised, Calm, and Neutral.

## Repository Contents

When uploading this project to GitHub or sharing the source code, the following files should be included:
- `dataset.py`: Contains the logic for downloading the RAVDESS dataset, extracting Mel-spectrograms from raw audio, and applying text transcriptions.
- `models.py`: Defines the neural network architectures.
- `train.py`: Handles the training loop, including data splitting, callback management (Early Stopping, Learning Rate Reduction), and model evaluation.
- `main.py`: The entry point for processing the dataset and kicking off the training pipeline.
- `live_predict.py`: A script that captures live audio from your microphone and runs it through the trained model for real-time emotion detection.
- `requirements.txt`: The list of Python dependencies required to run the project.
- `README.md`: This documentation file.
- `Technical_Report.md`: Extended technical details and previous iteration notes.

The `.gitignore` file is configured to exclude large dataset files, virtual environments, and temporary scripts from version control.

## Technical Architecture

The core of this system relies on converting raw audio waveforms into visual representations of sound, known as Mel-spectrograms. These spectrograms act as 2D images representing the frequency and amplitude of the audio over time. 

### Convolutional Neural Networks (CNN)
To process these spectrograms, the architecture utilizes a deep Convolutional Neural Network. CNNs are highly effective at image processing. The convolutional layers apply mathematical filters that slide across the spectrogram to detect and extract complex spatial features. In the context of audio, these features correlate to pitch variations, rhythm, and tone characteristics that humans naturally use to convey emotion. As the network gets deeper (using 4 sequential convolutional blocks), it extracts increasingly higher-level abstractions from the audio data.

### Global Average Pooling 2D
Traditional CNN architectures often flatten the final convolutional output into a massive 1D array before passing it to the dense classification layers. However, flattening creates millions of trainable parameters, which frequently leads to severe overfitting (where the model memorizes the training data but fails on new voices). 

To solve this and achieve over 67% accuracy, this model employs Global Average Pooling 2D. Instead of flattening, this operation takes the spatial average of each feature map, reducing each entire map to a single value. This drastically reduces the parameter count, acts as a structural regularizer to prevent overfitting, and allows the model to be robust to variations in the length of the spoken audio.

## Installation and Usage

1. Create a Python virtual environment and install the dependencies:
   ```bash
   python -m venv envemodet
   source envemodet/bin/activate
   pip install -r requirements.txt
   pip install sounddevice soundfile
   ```

2. Train the model (Optional, if you do not have the pre-trained weights):
   ```bash
   python main.py
   ```

3. Run live prediction using your microphone:
   ```bash
   python live_predict.py
   ```
