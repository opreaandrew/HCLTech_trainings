"""
Assignment 3:
create a translator app which takes your voice/speech as an input 
(in the language you have selected, give 5 language choices) convert it to speech in the language you selected as output (in the output also give 5 language choices)
"""

import os, argparse, tempfile
from gtts import gTTS
from pydub import AudioSegment
from pydub.playback import play
import speech_recognition as sr
from langchain_community.llms import Ollama
from deep_translator import GoogleTranslator

# Supported languages
LANGUAGES = {
    'en': 'English',
    'es': 'Spanish',
    'fr': 'French',
    'ro': 'Romanian',
    'hi': 'Hindi'
}

def recognize_speech(language: str = 'en') -> str | None:
    recognizer = sr.Recognizer()
    
    print(f"\nListening... (Speak in {LANGUAGES[language]})")
    
    with sr.Microphone() as source:
        # Adjust for ambient noise
        print("   Adjusting for background noise...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        
        print("   Ready! Start speaking...")
        try:
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=15)
            print("   Processing...")
            
            # Recognize speech using Google Speech Recognition
            text = recognizer.recognize_google(audio, language=language)
            return text
            
        except sr.WaitTimeoutError:
            print("   No speech detected (timeout)")
            return None
        except sr.UnknownValueError:
            print("   Could not understand audio")
            return None
        except sr.RequestError as e:
            print(f"   API error: {e}")
            return None

def translate_with_ollama(text: str, source_lang: str, target_lang: str, model: str = "gemma3:270m") -> str | None:
    if source_lang == target_lang:
        return text
        
    print(f"\nTranslating with Ollama ({model}) from {LANGUAGES[source_lang]} to {LANGUAGES[target_lang]}...")
    
    try:
        llm = Ollama(model=model, temperature=0.3)
        
        prompt = f"""Translate the following text from {LANGUAGES[source_lang]} to {LANGUAGES[target_lang]}.
        Only provide the translated text, no explanations or other words.
        
        Text: "{text}"
        Translation:"""
        
        response = llm.invoke(prompt)
        return response.strip().strip('"')
        
    except Exception as e:
        print(f"   Ollama translation error: {e}")
        return None

def translate_text(text: str, source_lang: str, target_lang: str, use_ollama: bool = False, ollama_model: str = "gemma3:270m") -> str | None:
    if use_ollama:
        return translate_with_ollama(text, source_lang, target_lang, ollama_model)
        
    if source_lang == target_lang:
        return text
    
    print(f"\nTranslating from {LANGUAGES[source_lang]} to {LANGUAGES[target_lang]}...")
    
    try:
        translator = GoogleTranslator(source=source_lang, target=target_lang)
        translated = translator.translate(text)
        return translated
    except Exception as e:
        print(f"   Translation error: {e}")
        return None

def text_to_speech(text: str, language: str = 'en', play_audio: bool = True) -> str | None:
    print(f"\nConverting to speech ({LANGUAGES[language]})...")
    
    try:
        # Define output file path
        output_path = os.path.join(os.getcwd(), "translation_output.mp3")
        
        # Generate speech
        tts = gTTS(text=text, lang=language, slow=False)
        tts.save(output_path)
        
        print(f"   Audio saved to: {output_path}")
        
        # Play audio if requested
        if play_audio:
            print("   Playing audio...")
            audio = AudioSegment.from_mp3(output_path)
            play(audio)
        
        return output_path
        
    except Exception as e:
        print(f"   TTS error: {e}")
        return None

def main() -> None:
    parser = argparse.ArgumentParser(description='Voice Translator App')
    parser.add_argument('--input_lang', choices=LANGUAGES.keys(), default='hi',
                       help='Input language (default: hi)')
    parser.add_argument('--output_lang', choices=LANGUAGES.keys(), default='en',
                       help='Output language (default: en)')
    parser.add_argument('--no-play', action='store_true',
                       help='Don\'t play output audio')
    parser.add_argument('--use-ollama', action='store_true',
                       help='Use Ollama for translation instead of Google Translate')
    parser.add_argument('--model', default='gemma3:270m',
                       help='Ollama model to use (default: gemma3:270m)')
    
    args = parser.parse_args()
    
    print("="*60)
    print("VOICE TRANSLATOR APP")
    print("="*60)
    print(f"\nInput Language:  {LANGUAGES[args.input_lang]}")
    print(f"Output Language: {LANGUAGES[args.output_lang]}")
    print(f"\nSupportedLanguages: {', '.join([f'{code}={name}' for code, name in LANGUAGES.items()])}")
    print("="*60)
    
    # Step 1: Recognize speech
    recognized_text = recognize_speech(args.input_lang)
    
    if not recognized_text:
        print("\nTranslation aborted: No speech recognized")
        return
    
    print(f"\nRecognized: \"{recognized_text}\"")
    
    # Step 2: Translate text
    translated_text = translate_text(recognized_text, args.input_lang, args.output_lang, 
                                   args.use_ollama, args.model)
    
    if not translated_text:
        print("\nTranslation aborted: Translation failed")
        return
    
    print(f"Translated: \"{translated_text}\"")
    
    # Step 3: Convert to speech
    audio_file = text_to_speech(translated_text, args.output_lang, play_audio=not args.no_play)
    
    if audio_file:
        print("\n" + "="*60)
        print("TRANSLATION COMPLETE")
        print("="*60)
        print(f"Input:  {recognized_text} ({LANGUAGES[args.input_lang]})")
        print(f"Output: {translated_text} ({LANGUAGES[args.output_lang]})")
        print(f"Audio:  {audio_file}")
        print("="*60)
    else:
        print("\nTranslation incomplete: TTS failed")

if __name__ == "__main__":
    main()
