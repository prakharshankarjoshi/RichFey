//! Conversation sessions and bounded context assembly.
//!
//! In v0.1, sessions live in memory for the lifetime of the runtime process.
//! There is no persistent memory, retrieval, or long-term storage.
//! The configurable limit bounds the number of messages in each assembled
//! provider request (system instruction + conversation history + new user
//! message).

use std::collections::HashMap;

use tokio::sync::Mutex;

use crate::error::ValidationError;
use crate::provider::{Message, Role};

/// Maximum allowed length of a session identifier.
pub const MAX_SESSION_ID_LEN: usize = 128;

/// Validates a caller-supplied session identifier.
pub fn validate_session_id(id: &str) -> Result<(), ValidationError> {
    if id.trim().is_empty() {
        return Err(ValidationError::new("session_id", "must not be blank"));
    }
    if id.len() > MAX_SESSION_ID_LEN {
        return Err(ValidationError::new(
            "session_id",
            format!("must be at most {MAX_SESSION_ID_LEN} characters"),
        ));
    }
    if id.chars().any(|c| c.is_control()) {
        return Err(ValidationError::new(
            "session_id",
            "must not contain control characters",
        ));
    }
    Ok(())
}

/// An in-memory conversation session containing user and assistant turns.
///
/// System instructions are compiled from the persona on each turn rather than
/// stored in history, so persona changes apply to subsequent messages.
#[derive(Debug, Clone)]
pub struct Session {
    /// Caller-visible session identifier.
    pub id: String,
    /// Ordered user and assistant messages.
    pub messages: Vec<Message>,
}

impl Session {
    /// Creates an empty session with the given identifier.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            messages: Vec::new(),
        }
    }

    /// Appends one user/assistant exchange and trims history to `max_messages`.
    pub fn append_turn(
        &mut self,
        user: impl Into<String>,
        assistant: impl Into<String>,
        max_messages: usize,
    ) {
        self.messages.push(Message::user(user));
        self.messages.push(Message::assistant(assistant));
        trim_history(&mut self.messages, max_messages);
    }
}

/// Assembles the ordered message list sent to a model provider.
#[derive(Debug, Clone, Copy)]
pub struct ContextAssembler {
    limit: usize,
}

impl ContextAssembler {
    /// Creates an assembler with a maximum message count of `limit`.
    ///
    /// Panics if `limit < 2` because at least the system instruction and the
    /// current user message must fit. Configuration validation normally catches
    /// this before construction.
    pub fn new(limit: usize) -> Self {
        assert!(limit >= 2, "context limit must be at least 2");
        Self { limit }
    }

    /// Maximum number of messages included in a single provider request.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Combines compiled system instructions, bounded history, and the new user message.
    pub fn assemble(&self, system: &str, history: &[Message], user_message: &str) -> Vec<Message> {
        let history_budget = self.limit.saturating_sub(2);
        let mut messages = Vec::with_capacity(self.limit);
        messages.push(Message::system(system));

        let mut start = history.len().saturating_sub(history_budget);
        // Avoid beginning the provider prompt with an orphaned assistant reply.
        while start < history.len() && history[start].role == Role::Assistant {
            start += 1;
        }
        messages.extend_from_slice(&history[start..]);
        messages.push(Message::user(user_message));
        messages
    }
}

/// Thread-safe in-memory store of conversation sessions.
pub struct SessionStore {
    sessions: Mutex<HashMap<String, Session>>,
    max_history_messages: usize,
}

impl SessionStore {
    /// Creates a store that keeps at most `max_history_messages` messages per session.
    pub fn new(max_history_messages: usize) -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            max_history_messages,
        }
    }

    /// Returns a copy of the message history for `id`, if the session exists.
    pub async fn history(&self, id: &str) -> Option<Vec<Message>> {
        self.sessions
            .lock()
            .await
            .get(id)
            .map(|s| s.messages.clone())
    }

    /// Appends a user/assistant exchange, creating the session if needed.
    pub async fn append_turn(&self, id: &str, user: String, assistant: String) {
        let mut sessions = self.sessions.lock().await;
        let session = sessions
            .entry(id.to_string())
            .or_insert_with(|| Session::new(id.to_string()));
        session.append_turn(user, assistant, self.max_history_messages);
    }

    /// Removes a session, returning whether one existed.
    pub async fn delete(&self, id: &str) -> bool {
        self.sessions.lock().await.remove(id).is_some()
    }
}

fn trim_history(messages: &mut Vec<Message>, max_messages: usize) {
    if messages.len() <= max_messages {
        return;
    }
    let mut start = messages.len() - max_messages;
    while start < messages.len() && messages[start].role == Role::Assistant {
        start += 1;
    }
    messages.drain(..start);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_history() -> Vec<Message> {
        vec![
            Message::user("u1"),
            Message::assistant("a1"),
            Message::user("u2"),
            Message::assistant("a2"),
            Message::user("u3"),
            Message::assistant("a3"),
        ]
    }

    #[test]
    fn assemble_includes_system_history_and_new_user_message() {
        let assembler = ContextAssembler::new(20);
        let messages = assembler.assemble("system", &sample_history(), "u4");
        assert_eq!(messages.len(), 8);
        assert_eq!(messages[0], Message::system("system"));
        assert_eq!(messages[7], Message::user("u4"));
    }

    #[test]
    fn assemble_enforces_context_limit_and_keeps_newest_turns() {
        let assembler = ContextAssembler::new(4);
        let messages = assembler.assemble("system", &sample_history(), "u4");
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0], Message::system("system"));
        assert_eq!(messages[1], Message::user("u3"));
        assert_eq!(messages[2], Message::assistant("a3"));
        assert_eq!(messages[3], Message::user("u4"));
    }

    #[test]
    fn assemble_never_starts_history_with_assistant() {
        let assembler = ContextAssembler::new(3);
        let messages = assembler.assemble("system", &sample_history(), "u4");
        assert_eq!(messages[0], Message::system("system"));
        assert_eq!(messages[1], Message::user("u4"));
    }

    #[test]
    fn session_trims_old_turns() {
        let mut session = Session::new("s1");
        session.append_turn("u1", "a1", 4);
        session.append_turn("u2", "a2", 4);
        session.append_turn("u3", "a3", 4);
        assert_eq!(session.messages.len(), 4);
        assert_eq!(session.messages[0], Message::user("u2"));
        assert_eq!(session.messages[3], Message::assistant("a3"));
    }

    #[tokio::test]
    async fn session_store_preserves_and_deletes_history() {
        let store = SessionStore::new(10);
        assert!(store.history("s1").await.is_none());
        store.append_turn("s1", "hello".into(), "hi".into()).await;
        store.append_turn("s1", "again".into(), "yes".into()).await;
        assert_eq!(store.history("s1").await.unwrap().len(), 4);
        assert!(store.delete("s1").await);
        assert!(!store.delete("s1").await);
        assert!(store.history("s1").await.is_none());
    }

    #[test]
    fn validates_session_id() {
        assert!(validate_session_id("abc-123").is_ok());
        assert!(validate_session_id("  ").is_err());
        assert!(validate_session_id(&"x".repeat(129)).is_err());
        assert!(validate_session_id("bad\nid").is_err());
    }
}
