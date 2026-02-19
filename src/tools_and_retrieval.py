"""
Tools and Retrieval Module
=====================================
Contains the tool registry and retrieval components.
Adapted from HW2 with improvements for multi-agent architecture.

Usage:
    from tools_and_retrieval import ToolRegistry, RetrievalModule, SemanticChunker
"""

import os
import json
import secrets
import string
from typing import Dict, List, Optional, Any
from datetime import datetime

import chromadb
from chromadb.utils import embedding_functions


# ==================== Configuration ====================

CONFIG = {
    "chunk_size": 512,
    "chunk_overlap": 50,
    "top_k_retrieval": 5,
    "embedding_model": "all-MiniLM-L6-v2"
}


# ==================== Simulated Databases ====================

SIMULATED_AD_DATABASE = {
    "john.doe@company.com": {
        "user_id": "EMP001",
        "name": "John Doe",
        "department": "Engineering",
        "account_status": "locked",
        "last_login": "2026-02-01T09:30:00",
        "password_expiry": "2026-01-15T00:00:00",
        "groups": ["engineering", "vpn-users", "github-access"]
    },
    "jane.smith@company.com": {
        "user_id": "EMP002",
        "name": "Jane Smith",
        "department": "Marketing",
        "account_status": "active",
        "last_login": "2026-02-04T08:15:00",
        "password_expiry": "2026-03-20T00:00:00",
        "groups": ["marketing", "vpn-users"]
    },
    "bob.wilson@company.com": {
        "user_id": "EMP003",
        "name": "Bob Wilson",
        "department": "Finance",
        "account_status": "active",
        "last_login": "2026-02-18T10:00:00",
        "password_expiry": "2026-04-01T00:00:00",
        "groups": ["finance", "reporting-users"]
    }
}

SIMULATED_TICKETS = {
    "INC0012345": {
        "sys_id": "abc123def456",
        "number": "INC0012345",
        "short_description": "Cannot login to account",
        "description": "User reports being unable to login since this morning. Gets invalid password error.",
        "status": "new",
        "priority": "medium",
        "caller_id": "john.doe@company.com",
        "created_at": "2026-02-04T10:00:00"
    },
    "INC0012346": {
        "sys_id": "def456ghi789",
        "number": "INC0012346",
        "short_description": "VPN authentication failed",
        "description": "User working from home cannot connect to VPN. Authentication failed error.",
        "status": "new",
        "priority": "medium",
        "caller_id": "jane.smith@company.com",
        "created_at": "2026-02-05T09:00:00"
    }
}


# ==================== Semantic Chunker ====================

class SemanticChunker:
    """Semantic chunking with boundary awareness."""
    
    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.boundary_markers = [
            "\n## ",      
            "\n### ",     
            "\nStep ",    
            "\nSolution:", 
            "\nSymptoms:", 
            "\nCause:",    
            "\n\n",       
        ]
    
    def chunk_document(self, text: str, doc_id: str) -> List[Dict]:
        """Split document into semantically meaningful chunks"""
        chunks = []
        sections = self._split_by_boundaries(text)
        
        for i, section in enumerate(sections):
            if len(section) > self.chunk_size:
                sub_chunks = self._sliding_window_chunk(section)
                for j, sub_chunk in enumerate(sub_chunks):
                    chunks.append({
                        "id": f"{doc_id}_chunk_{i}_{j}",
                        "text": sub_chunk,
                        "doc_id": doc_id,
                        "chunk_index": len(chunks)
                    })
            else:
                chunks.append({
                    "id": f"{doc_id}_chunk_{i}",
                    "text": section,
                    "doc_id": doc_id,
                    "chunk_index": len(chunks)
                })
        
        return chunks
    
    def _split_by_boundaries(self, text: str) -> List[str]:
        """Split text at semantic boundaries"""
        sections = [text]
        
        for marker in self.boundary_markers:
            new_sections = []
            for section in sections:
                parts = section.split(marker)
                for i, part in enumerate(parts):
                    if i > 0:
                        part = marker.strip() + " " + part
                    if part.strip():
                        new_sections.append(part.strip())
            sections = new_sections if new_sections else sections
        
        return [s for s in sections if len(s) > 20]
    
    def _sliding_window_chunk(self, text: str) -> List[str]:
        """Fallback sliding window for large sections"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            if end < len(text):
                for punct in ['. ', '! ', '? ', '\n']:
                    last_punct = text[start:end].rfind(punct)
                    if last_punct != -1:
                        end = start + last_punct + 1
                        break
            
            chunks.append(text[start:end].strip())
            start = end - self.overlap
        
        return chunks


# ==================== Retrieval Module ====================

class RetrievalModule:
    """Vector database retrieval module using ChromaDB."""
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=CONFIG["embedding_model"]
        )
        
        self.collection = self.chroma_client.get_or_create_collection(
            name="it_knowledge_base",
            embedding_function=self.embedding_fn,
            metadata={"description": "IT Support Knowledge Base Documentation"}
        )
        
        self.chunker = SemanticChunker(
            chunk_size=CONFIG["chunk_size"],
            overlap=CONFIG["chunk_overlap"]
        )
        
        doc_count = self.collection.count()
        print(f"ChromaDB initialized at: {persist_directory}")
        print(f"Collection 'it_knowledge_base' contains {doc_count} chunks")
    
    def is_empty(self) -> bool:
        """Check if the collection has any documents"""
        return self.collection.count() == 0
    
    def get_document_count(self) -> int:
        """Get the number of chunks in the collection"""
        return self.collection.count()
    
    def ingest_documents(self, documents: List[Dict[str, str]]):
        """Ingest documents into ChromaDB"""
        all_chunks = []
        all_ids = []
        all_metadata = []
        
        for doc in documents:
            chunks = self.chunker.chunk_document(doc["content"], doc["id"])
            
            for chunk in chunks:
                all_chunks.append(chunk["text"])
                all_ids.append(chunk["id"])
                all_metadata.append({
                    "doc_id": doc["id"],
                    "title": doc["title"],
                    "category": doc.get("category", "general"),
                    "chunk_index": chunk["chunk_index"]
                })
        
        if all_chunks:
            self.collection.add(
                documents=all_chunks,
                ids=all_ids,
                metadatas=all_metadata
            )
            print(f"Ingested {len(all_chunks)} chunks from {len(documents)} documents")
    
    def search(self, query: str, top_k: int = None, category_filter: str = None) -> List[Dict]:
        """Search for relevant documents"""
        top_k = top_k or CONFIG["top_k_retrieval"]
        
        where_filter = None
        if category_filter:
            where_filter = {"category": category_filter}
        
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where_filter
        )
        
        formatted_results = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                formatted_results.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": 1 - (results["distances"][0][i] if results["distances"] else 0)
                })
        
        return formatted_results
    
    def clear_collection(self):
        """Clear all documents from collection"""
        try:
            self.chroma_client.delete_collection("it_knowledge_base")
            self.collection = self.chroma_client.get_or_create_collection(
                name="it_knowledge_base",
                embedding_function=self.embedding_fn,
                metadata={"description": "IT Support Knowledge Base Documentation"}
            )
            print("Collection cleared and recreated")
        except Exception as e:
            print(f"Error clearing collection: {e}")


# ==================== Tool Registry ====================

class ToolRegistry:
    """Central registry for all available tools."""
    
    def __init__(self):
        self.tools: Dict[str, Dict] = {}
    
    def register(self, name: str, func, description: str, parameters: dict):
        """Register a tool with its schema"""
        self.tools[name] = {
            "function": func,
            "description": description,
            "parameters": parameters
        }
    
    def get_tool_schemas(self) -> List[Dict]:
        """Get OpenAI function-calling compatible schemas"""
        schemas = []
        for name, tool in self.tools.items():
            schemas.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool["description"],
                    "parameters": tool["parameters"]
                }
            })
        return schemas
    
    def execute(self, name: str, parameters: dict) -> Dict:
        """Execute a tool by name"""
        if name not in self.tools:
            return {"success": False, "error": f"Tool '{name}' not found"}
        
        try:
            return self.tools[name]["function"](**parameters)
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def list_tools(self) -> List[str]:
        """List all registered tool names"""
        return list(self.tools.keys())


# ==================== Tool Implementations ====================

def active_directory_tool(action: str, user_identifier: str, new_password: str = None) -> Dict:
    """
    Simulated Active Directory tool for user management.
    Actions: get_user_status, reset_password, unlock_account, get_group_membership
    """
    valid_actions = ["get_user_status", "reset_password", "unlock_account", "get_group_membership"]
    if action not in valid_actions:
        return {"success": False, "error_code": "INVALID_ACTION", "error_message": f"Invalid action. Must be one of: {valid_actions}"}
    
    user = SIMULATED_AD_DATABASE.get(user_identifier)
    if not user:
        return {"success": False, "error_code": "AD_USER_NOT_FOUND", "error_message": f"User '{user_identifier}' not found in Active Directory"}
    
    if action == "get_user_status":
        return {
            "success": True,
            "data": {
                "account_status": user["account_status"],
                "last_login": user["last_login"],
                "password_expiry": user["password_expiry"],
                "department": user["department"]
            }
        }
    
    elif action == "unlock_account":
        SIMULATED_AD_DATABASE[user_identifier]["account_status"] = "active"
        return {
            "success": True,
            "data": {
                "account_status": "active",
                "message": f"Account for {user_identifier} has been unlocked"
            }
        }
    
    elif action == "reset_password":
        chars = string.ascii_letters + string.digits + "!@#$%^&*"
        temp_password = ''.join(secrets.choice(chars) for _ in range(14))
        
        return {
            "success": True,
            "data": {
                "message": f"Password reset for {user_identifier}",
                "temporary_password": temp_password,
                "must_change_on_login": True
            }
        }
    
    elif action == "get_group_membership":
        return {
            "success": True,
            "data": {
                "groups": user["groups"]
            }
        }


def servicenow_ticket_tool(action: str, ticket_id: str = None, update_fields: dict = None, comment_text: str = None) -> Dict:
    """
    Simulated ServiceNow ticket management tool.
    Actions: get_ticket, update_ticket, add_comment, change_status
    """
    valid_actions = ["get_ticket", "update_ticket", "add_comment", "change_status"]
    if action not in valid_actions:
        return {"success": False, "error": f"Invalid action. Must be one of: {valid_actions}"}
    
    if action == "get_ticket":
        if not ticket_id:
            return {"success": False, "error_code": "MISSING_TICKET_ID", "error": "ticket_id is required"}
        
        ticket = SIMULATED_TICKETS.get(ticket_id)
        if not ticket:
            return {"success": False, "error_code": "SNOW_TICKET_NOT_FOUND", "error": f"Ticket {ticket_id} not found"}
        
        return {"success": True, "ticket": ticket}
    
    elif action == "update_ticket":
        if not ticket_id or not update_fields:
            return {"success": False, "error": "ticket_id and update_fields are required"}
        
        if ticket_id in SIMULATED_TICKETS:
            SIMULATED_TICKETS[ticket_id].update(update_fields)
            return {"success": True, "ticket": SIMULATED_TICKETS[ticket_id], "message": "Ticket updated successfully"}
        return {"success": False, "error_code": "SNOW_TICKET_NOT_FOUND", "error": f"Ticket {ticket_id} not found"}
    
    elif action == "add_comment":
        if not ticket_id or not comment_text:
            return {"success": False, "error": "ticket_id and comment_text are required"}
        
        return {
            "success": True,
            "message": f"Comment added to ticket {ticket_id}",
            "comment": comment_text
        }
    
    elif action == "change_status":
        if not ticket_id or not update_fields or "status" not in update_fields:
            return {"success": False, "error": "ticket_id and status in update_fields are required"}
        
        valid_statuses = ["new", "in_progress", "pending", "resolved", "closed"]
        new_status = update_fields["status"]
        
        if new_status not in valid_statuses:
            return {"success": False, "error_code": "SNOW_INVALID_TRANSITION", "error": f"Invalid status. Must be one of: {valid_statuses}"}
        
        if ticket_id in SIMULATED_TICKETS:
            SIMULATED_TICKETS[ticket_id]["status"] = new_status
            return {"success": True, "ticket": SIMULATED_TICKETS[ticket_id], "message": f"Status changed to {new_status}"}
        return {"success": False, "error": f"Ticket {ticket_id} not found"}


def create_tool_registry(retrieval_module: RetrievalModule = None) -> ToolRegistry:
    """Create and populate a tool registry with all available tools."""
    registry = ToolRegistry()
    
    # Register Active Directory Tool
    registry.register(
        name="active_directory_tool",
        func=active_directory_tool,
        description="Query and modify user accounts in Active Directory. Use for checking account status, resetting passwords, unlocking accounts, and viewing group memberships.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["get_user_status", "reset_password", "unlock_account", "get_group_membership"],
                    "description": "The action to perform"
                },
                "user_identifier": {
                    "type": "string",
                    "description": "Email address or employee ID of the user"
                },
                "new_password": {
                    "type": "string",
                    "description": "New password (only for reset_password action)"
                }
            },
            "required": ["action", "user_identifier"]
        }
    )
    
    # Register ServiceNow Tool
    registry.register(
        name="servicenow_ticket_tool",
        func=servicenow_ticket_tool,
        description="Manage IT support tickets in ServiceNow. Use for getting ticket details, updating tickets, adding comments, and changing ticket status.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["get_ticket", "update_ticket", "add_comment", "change_status"],
                    "description": "The action to perform"
                },
                "ticket_id": {
                    "type": "string",
                    "description": "ServiceNow ticket number (e.g., INC0012345)"
                },
                "update_fields": {
                    "type": "object",
                    "description": "Fields to update (status, priority, resolution_notes, etc.)"
                },
                "comment_text": {
                    "type": "string",
                    "description": "Comment text to add to the ticket"
                }
            },
            "required": ["action"]
        }
    )
    
    # Register Knowledge Base Search Tool (if retrieval module provided)
    if retrieval_module:
        def knowledge_base_search(query: str, category: str = None, limit: int = 5) -> Dict:
            try:
                results = retrieval_module.search(query, top_k=limit, category_filter=category)
                formatted_results = []
                for r in results:
                    formatted_results.append({
                        "article_id": r["metadata"].get("doc_id", "unknown"),
                        "title": r["metadata"].get("title", "Untitled"),
                        "category": r["metadata"].get("category", "general"),
                        "content": r["content"],
                        "relevance_score": round(r["score"], 3)
                    })
                return {
                    "success": True,
                    "results": formatted_results,
                    "total_results": len(formatted_results)
                }
            except Exception as e:
                return {"success": False, "error_code": "KB_SEARCH_ERROR", "error": str(e)}
        
        registry.register(
            name="knowledge_base_search_tool",
            func=knowledge_base_search,
            description="Search the internal IT knowledge base for solutions, runbooks, and troubleshooting guides. Returns relevant articles based on semantic similarity.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language search query describing the issue or topic"
                    },
                    "category": {
                        "type": "string",
                        "enum": ["account_management", "network", "remote_desktop", "software", "active_directory"],
                        "description": "Filter results by category (optional)"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 5)"
                    }
                },
                "required": ["query"]
            }
        )
    
    return registry


if __name__ == "__main__":
    print("Tools and Retrieval module loaded successfully!")
    print("\nAvailable components:")
    print("  - SemanticChunker")
    print("  - RetrievalModule")
    print("  - ToolRegistry")
    print("  - create_tool_registry()")
    
    # Test tool registry
    registry = create_tool_registry()
    print(f"\nRegistered tools: {registry.list_tools()}")
