from support_agent.workflow.llm import get_llm

def main():
    llm=get_llm()
    result=llm.invoke("Who is Barak Obama?")
    print(result.content)


if __name__=="__main__":
    main()
