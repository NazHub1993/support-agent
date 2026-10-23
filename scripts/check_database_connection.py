from support_agent.config import get_settings
import psycopg

s=get_settings()
conn=psycopg.connect(s.database_url.get_secret_value(),connect_timeout=10)

print("Supabase Connection Successful")