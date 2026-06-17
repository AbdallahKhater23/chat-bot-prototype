import json
import random
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

with open("intents.json", "r") as file:
    data = json.load(file)

all_patterns = []
patterns_to_tag = {}

for intents in data["intents"]:
    for patterns in intents["patterns"]:
        lowercase_patterns = patterns.lower()
        all_patterns.append(lowercase_patterns)
        patterns_to_tag[lowercase_patterns] = intents["tag"]
cv = CountVectorizer()
Trained_vec = cv.fit_transform(all_patterns).toarray()


def get_response_chat(user_text):
    user_text = user_text.lower()
    user_vector = cv.transform([user_text]).toarray()
    similarity = cosine_similarity(user_vector, Trained_vec)[0]
    best_match_indx = np.argmax(similarity)
    highest_score = similarity[best_match_indx]
    if highest_score < 0.25:
        return "🤖: I'm sorry, I don't understand that yet. Can I help you with something else?"
    matched_pattern = all_patterns[best_match_indx]
    matched_tag = patterns_to_tag[matched_pattern]
    for intent in data["intents"]:
        if intent["tag"] == matched_tag:
            return "🤖: " + random.choice(intent["responses"])
            print("⚡ J.A.R.V.I.S Chatbot Initialized! Type 'exit' to quit. ⚡")


while True:
    user_input = input("\nYou:")
    if user_input.lower() == "exist":
        print("🤖: Goodbye!")
        break
    response = get_response_chat(user_input)
    print(response)
