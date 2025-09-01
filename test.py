# Import InferenceClient from huggingface_hub
# InferenceClient is a helper class that makes it easy to interact with Hugging Face models
from huggingface_hub import InferenceClient  

# Import getpass
# getpass is used to securely input text (like passwords or tokens) without displaying it on screen
from getpass import getpass  

# Import textwrap
# textwrap is used to format long text into neatly wrapped lines for better readability
import textwrap  

# Ask the user to enter their Hugging Face token securely
HF_Token = getpass("Enter token..")  

# Create an InferenceClient object to interact with the chosen model
# Here, we are using the Mistral-7B-Instruct model
client = InferenceClient(model="HuggingFaceH4/zephyr-7b-alpha", token=HF_Token)  

# Take user input for the chat prompt
user_input = input("Enter input..")  

# Define the conversation messages
# "system" sets the assistant's behavior
# "user" defines the input provided by the user
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": user_input}
]

# Generate a chat-based response using the client
# chat_completion handles conversation in role-based message format
response = client.chat_completion(messages=messages)  

# Print the model's response in a nicely wrapped format
# textwrap.fill() ensures the output doesn't go in one long line
print(textwrap.fill(response.choices[0].message.content.strip(), width=80))