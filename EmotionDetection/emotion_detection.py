import json
import requests


def emotion_detector(text_to_analyze):
    """Run emotion detection on the given text and return the emotion scores
    together with the dominant emotion. For blank input (status code 400),
    every value in the returned dictionary is None."""
    url = 'https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict'
    headers = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
    input_json = {"raw_document": {"text": text_to_analyze}}

    response = requests.post(url, json=input_json, headers=headers)

    # Blank entries: the service answers with status code 400
    if response.status_code == 400:
        return {
            'anger': None,
            'disgust': None,
            'fear': None,
            'joy': None,
            'sadness': None,
            'dominant_emotion': None
        }

    # Convert the response text into a dictionary
    formatted_response = json.loads(response.text)

    # Extract the required emotions and their scores
    emotions = formatted_response['emotionPredictions'][0]['emotion']
    emotion_scores = {
        'anger': emotions['anger'],
        'disgust': emotions['disgust'],
        'fear': emotions['fear'],
        'joy': emotions['joy'],
        'sadness': emotions['sadness']
    }

    # Find the dominant emotion (the one with the highest score)
    dominant_emotion = max(emotion_scores, key=emotion_scores.get)

    return {**emotion_scores, 'dominant_emotion': dominant_emotion}