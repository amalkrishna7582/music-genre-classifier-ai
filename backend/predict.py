"""
Prediction module for music genre classification.

This module loads a trained model and makes predictions on new audio files.
"""

import os
import pickle
import numpy as np
from pathlib import Path
from feature_extraction import extract_features
from config import MODEL_PATH, LABEL_ENCODER_PATH


class GenreClassifier:
    """
    Genre classification class for making predictions on audio files.
    """
    
    def __init__(self, model_path: str = MODEL_PATH, 
                 label_encoder_path: str = LABEL_ENCODER_PATH):
        """
        Initialize the classifier by loading the model and label encoder.
        
        Args:
            model_path: Path to the saved model pickle file
            label_encoder_path: Path to the saved label encoder pickle file
        """
        self.model = None
        self.label_encoder = None
        self.model_path = model_path
        self.label_encoder_path = label_encoder_path
        
        self._load_model()
    
    def _load_model(self):
        """Load the trained model and label encoder from disk."""
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Model file not found: {self.model_path}\n"
                    f"Please train the model first using train_model.py"
                )
            
            if not os.path.exists(self.label_encoder_path):
                raise FileNotFoundError(
                    f"Label encoder file not found: {self.label_encoder_path}\n"
                    f"Please train the model first using train_model.py"
                )
            
            # Load model
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            # Load label encoder
            with open(self.label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            print(f"Model loaded successfully from {self.model_path}")
            print(f"Available genres: {list(self.label_encoder.classes_)}")
            
        except Exception as e:
            raise Exception(f"Error loading model: {str(e)}")
    
    def predict(self, audio_path: str) -> dict:
        """
        Predict the genre of an audio file.
        
        Args:
            audio_path: Path to the audio file (.wav)
        
        Returns:
            Dictionary with 'genre' and 'probabilities' keys
        """
        if self.model is None or self.label_encoder is None:
            raise ValueError("Model not loaded. Please initialize the classifier first.")
        
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Extract features
        features = extract_features(audio_path)
        
        if features is None:
            raise ValueError(f"Failed to extract features from {audio_path}")
        
        # Reshape for single prediction
        features = features.reshape(1, -1)
        
        # Predict
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]
        
        # Decode label
        genre = self.label_encoder.inverse_transform([prediction])[0]
        
        # Get probabilities for all genres
        genre_probs = {
            genre_name: float(prob) 
            for genre_name, prob in zip(self.label_encoder.classes_, probabilities)
        }
        
        return {
            'genre': genre,
            'confidence': float(probabilities[prediction]),
            'probabilities': genre_probs
        }
    
    def predict_batch(self, audio_paths: list) -> list:
        """
        Predict genres for multiple audio files.
        
        Args:
            audio_paths: List of paths to audio files
        
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for audio_path in audio_paths:
            try:
                result = self.predict(audio_path)
                result['file'] = audio_path
                results.append(result)
            except Exception as e:
                print(f"Error predicting {audio_path}: {str(e)}")
                results.append({
                    'file': audio_path,
                    'error': str(e)
                })
        
        return results


def main():
    """Example usage of the GenreClassifier."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <audio_file_path>")
        print("Example: python predict.py dataset/genres/blues/blues.00000.wav")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    
    try:
        # Initialize classifier
        classifier = GenreClassifier()
        
        # Make prediction
        result = classifier.predict(audio_path)
        
        print(f"\nFile: {audio_path}")
        print(f"Predicted Genre: {result['genre']}")
        print(f"Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
        print("\nAll Genre Probabilities:")
        for genre, prob in sorted(result['probabilities'].items(), 
                                  key=lambda x: x[1], reverse=True):
            print(f"  {genre}: {prob:.4f} ({prob*100:.2f}%)")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
