"""
Assignment 4:
create a toolchain with LLM, langchain and nosql database such as mongodb or redis
and upload your information on to the nosql database and query it through an LLM
"""

import redis, json, argparse
from langchain import hub
from langchain.tools import Tool
from langchain_community.llms import Ollama
from langchain.memory import ConversationBufferMemory
from langchain.agents import create_structured_chat_agent, AgentExecutor

class RedisDatabase:
    def __init__(self, host: str = 'localhost', port: int = 6379, db: int = 0) -> None:
        print(f"Connecting to Redis at {host}:{port}...")
        self.client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
        try:
            self.client.ping()
            print("Connected to Redis")
        except redis.ConnectionError:
            print("Failed to connect to Redis. Make sure Redis is running:")
            print("   Install: sudo apt-get install redis-server")
            print("   Start:   sudo service redis-server start")
            raise
    
    def upload_data(self, data: list[dict], prefix: str = "data") -> None:
        print(f"\nUploading {len(data)} records to Redis...")
        for idx, record in enumerate(data):
            key = f"{prefix}:{idx}"
            self.client.set(key, json.dumps(record))
        print(f"Uploaded {len(data)} records")
    
    def get_all_data(self, prefix: str = "data") -> list[dict]:
        """Get all data with given prefix"""
        keys = self.client.keys(f"{prefix}:*")
        data = []
        for key in keys:
            value = self.client.get(key)
            if value:
                data.append(json.loads(value))
        return data
    
    def search_by_field(self, field: str, value: str, prefix: str = "data") -> list[dict]:
        """Search records by field value"""
        all_data = self.get_all_data(prefix)
        results = [d for d in all_data if d.get(field) == value]
        return results
    
    def count_records(self, prefix: str = "data") -> int:
        """Count total records"""
        return len(self.client.keys(f"{prefix}:*"))

def create_llm_agent(db: RedisDatabase, model: str = "qwen3:4b") -> AgentExecutor:
    # Initialize Ollama
    llm = Ollama(model=model, temperature=0)
    
    # Define tools for the agent
    tools = [
        Tool(
            name="get_all_records",
            func=lambda x: str(db.get_all_data()),
            description="Get all records from the database. Input should be empty string ''"
        ),
        Tool(
            name="count_records",
            func=lambda x: str(db.count_records()),
            description="Count total number of records in database. Input should be empty string ''"
        ),
        Tool(
            name="search_by_name",
            func=lambda x: str(db.search_by_field("name", x)),
            description="Search for records by name. Input should be the name to search for"
        ),
        Tool(
            name="search_by_email",
            func=lambda x: str(db.search_by_field("email", x)),
            description="Search for records by email. Input should be the email to search for"
        )
    ]
    
    # Create memory
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    
    # Get prompt template
    prompt = hub.pull("hwchase17/structured-chat-agent")
    
    # Create agent
    agent = create_structured_chat_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True
    )
    
    return agent_executor

def main() -> None:
    parser = argparse.ArgumentParser(description='LLM + NoSQL Toolchain')
    parser.add_argument('--upload', help='JSON file to upload to database')
    parser.add_argument('--query', help='Natural language query to ask the LLM')
    parser.add_argument('--model', default='qwen3:4b', help='Ollama model (default: qwen3:4b)')
    parser.add_argument('--host', default='localhost', help='Redis host')
    parser.add_argument('--port', type=int, default=6379, help='Redis port')
    
    args = parser.parse_args()
    
    print("="*60)
    print("LLM + NOSQL TOOLCHAIN")
    print("="*60)
    
    # Initialize database
    db = RedisDatabase(host=args.host, port=args.port)
    
    # Upload data if provided
    if args.upload:
        print(f"\nLoading data from: {args.upload}")
        with open(args.upload, 'r') as f:
            data = json.load(f)
        db.upload_data(data)
    
    # Query database if provided
    if args.query:
        print(f"\nInitializing LLM agent with Ollama ({args.model})...")
        agent = create_llm_agent(db, args.model)
        
        print("\n" + "="*60)
        print("QUERY")
        print("="*60)
        print(f"Question: {args.query}")
        print("\n" + "-"*60)
        
        # Execute query
        result = agent.invoke({"input": args.query})
        
        print("\n" + "="*60)
        print("ANSWER")
        print("="*60)
        print(result['output'])
        print("="*60)
    
    if not args.upload and not args.query:
        print("\nPlease provide --upload or --query argument")
        print("   Examples:")
        print("   python project4.py --upload data.json")
        print("   python project4.py --query 'How many users are in the database?'")

if __name__ == "__main__":
    main()
