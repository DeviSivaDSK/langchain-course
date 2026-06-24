import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

load_dotenv()  # take environment variables from .env.


def main():
    print("Hello from langchain-course!")

    information = """
    Shiva, also known as Mahadeva and Hara, is one of the principal deities of
    Hinduism. In Shaivism, he is regarded as the Supreme Being. Shiva is often
    described as the god who creates, protects, and transforms the universe.

    Shiva is part of the Trimurti, the Hindu trinity of Brahma, Vishnu, and
    Shiva. He is commonly known as the Destroyer, representing transformation
    and renewal rather than simply destruction.

    Shiva is depicted in both peaceful and fierce forms. In his peaceful form,
    he is shown as a yogi living an ascetic life on Mount Kailasa. He is also
    portrayed as a householder with his wife Parvati and their children,
    Ganesha and Kartikeya. In his fierce forms, he is often shown defeating
    demons.

    Shiva is associated with yoga, meditation, and the arts. Common symbols of
    Shiva include the serpent Vasuki around his neck, the crescent moon, the
    river Ganga flowing from his hair, a third eye on his forehead, a trident,
    and a small drum. He is often worshiped in the form of a lingam.

    Shiva is widely revered by Hindus in India, Nepal, Bangladesh, Sri Lanka,
    Indonesia, and other parts of the world.

    Lingam
    The lingam is an important aniconic representation of Shiva. The word
    "linga" means sign, mark, or emblem. Hindu texts describe it as a symbol
    of the formless and unchanging ultimate reality, as well as the creative
    energy present in nature.

    Avatars
    Hindu scriptures occasionally describe forms or portions of Shiva, but the
    idea of Shiva having avatars is not universally accepted in Shaivism. The
    Linga Purana lists twenty-eight forms of Shiva that are sometimes treated
    as avatars. This concept is less central in Shaivism than Vishnu's avatars
    are in Vaishnavism. Some traditions associate figures such as Hanuman,
    the sage Durvasa, and Adi Shankara with Shiva.
    """

    summary_template = """
    Gives the information {information} about a person I want you to create:
    1. A short summary of the person in a few sentences.
    2. Two interesting facts about the person.
    """
    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    ) 

    llm = ChatOpenAI(
        model_name="gpt-5-nano",
        temperature=0
        )

    # llm = ChatOllama(
    #     model="gemma3:270m",
    #     temperature=0,
    # )

    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})

    print("Response from the model:")
    print(response.content)


if __name__ == "__main__":
    main()
