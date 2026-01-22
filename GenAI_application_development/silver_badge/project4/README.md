# Assignment 4: LLM + NoSQL Toolchain

## Overview
Query a Redis NoSQL database using natural language powered by LangChain and Ollama.

## Features
- Upload JSON data to Redis
- Natural language queries via LLM
- LangChain agent with database tools
- Supports complex queries and aggregations

## Prerequisites

### 1. Install Redis
**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install redis-server
sudo service redis-server start
```

**macOS:**
```bash
brew install redis
brew services start redis
```

**Verify Redis is running:**
```bash
redis-cli ping
# Should return: PONG
```

### 2. Install Ollama
Make sure Ollama is installed with a model (e.g., qwen3:4b, llama3.2, gemma3:270m)

### 3. Python Dependencies
```bash
pip install -r requirements.txt
```

## Usage

### 1. Upload Data to Redis
```bash
python project4.py --upload sample_data.json
```

### 2. Query with Natural Language
```bash
python project4.py --query "How many users are in the database?"
# Or with a different model:
python project4.py --query "How many users are in the database?" --model llama3.2
```

### Options:
- `--upload`: JSON file to upload to Redis
- `--query`: Natural language query
- `--model`: Ollama model (default: qwen3:4b)
- `--host`: Redis host (default: localhost)
- `--port`: Redis port (default: 6379)

## Example Queries

**Count records:**
```bash
python project4.py --query "How many records are there?"
```

**Find by name:**
```bash
python project4.py --query "Find the user named John Doe"
```

**Search by email:**
```bash
python project4.py --query "What is the email of Jane Smith?"
```

**Get all data:**
```bash
python project4.py --query "Show me all users in the database"
```

## How It Works

1. **Data Upload**: JSON data is stored in Redis with key-value pairs
2. **Tool Creation**: LangChain tools wrap Redis operations
3. **Agent Setup**: LLM agent uses tools to answer queries
4. **Query Execution**: Natural language → tool selection → database query → response

## Available Tools

- `get_all_records`: Retrieve all database records
- `count_records`: Count total number of records
- `search_by_name`: Find records by name
- `search_by_email`: Find records by email

## Sample Data Format

```json
[
  {
    "name": "John Doe",
    "email": "john@example.com",
    "age": 30,
    "city": "New York"
  }
]
```

## Troubleshooting

**Redis connection failed:**
- Check if Redis is running: `sudo service redis-server status`
- Test connection: `redis-cli ping`
- Start Redis: `sudo service redis-server start`

**LLM errors:**
- Verify Ollama is running: `ollama list`
- Pull model if needed: `ollama pull qwen3:4b`
- Or use existing models: `--model llama3.2` or `--model gemma3:270m`

## Notes

- Data persists in Redis until cleared
- Agent uses verbose mode to show reasoning
- Extend with more tools for complex operations
- Consider MongoDB for more complex document structures
