//! Provider-independent persona definition and compilation into system instructions.

use serde::{Deserialize, Serialize};

use crate::error::ValidationError;
use crate::provider::Message;

/// Preferred response length, expressed in natural language to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verbosity {
    /// Short, direct answers.
    Concise,
    /// Moderate detail (default when omitted).
    Balanced,
    /// Thorough, explanatory answers.
    Detailed,
}

impl Verbosity {
    fn as_instruction(self) -> &'static str {
        match self {
            Verbosity::Concise => "Keep responses concise.",
            Verbosity::Balanced => "Provide balanced, moderately detailed responses.",
            Verbosity::Detailed => "Provide thorough, detailed explanations.",
        }
    }
}

/// Optional behavioural configuration for an AI persona.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Behaviour {
    /// Desired conversational tone (for example `"patient"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone: Option<String>,
    /// Preferred answer length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<Verbosity>,
    /// Desired level of formality (for example `"friendly"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formality: Option<String>,
    /// Additional behavioural constraints phrased as plain instructions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<String>,
}

impl Behaviour {
    /// Validates all configured behavioural fields.
    pub fn validate(&self) -> Result<(), ValidationError> {
        validate_optional_text("behaviour.tone", self.tone.as_deref(), 64)?;
        validate_optional_text("behaviour.formality", self.formality.as_deref(), 64)?;
        if self.constraints.len() > 16 {
            return Err(ValidationError::new(
                "behaviour.constraints",
                "at most 16 constraints are allowed",
            ));
        }
        for (idx, constraint) in self.constraints.iter().enumerate() {
            validate_optional_text("behaviour.constraints", Some(constraint), 500).map_err(
                |mut err| {
                    err.message = format!("constraint {idx}: {}", err.message);
                    err
                },
            )?;
        }
        Ok(())
    }
}

/// Configuration describing an AI's identity, instructions and behaviour.
///
/// This structure contains no provider-specific fields: the same persona can
/// be compiled once and sent to any [`crate::provider::ModelProvider`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Persona {
    /// Display name of the AI (for example `"MathTutor"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Functional role (for example `"educator"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Free-form persona instructions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Optional behavioural settings.
    #[serde(default)]
    pub behaviour: Behaviour,
}

impl Persona {
    /// Validates lengths and ensures configured text fields are not blank.
    pub fn validate(&self) -> Result<(), ValidationError> {
        validate_optional_text("persona.name", self.name.as_deref(), 128)?;
        validate_optional_text("persona.role", self.role.as_deref(), 256)?;
        validate_optional_text("persona.instructions", self.instructions.as_deref(), 8_000)?;
        self.behaviour.validate()
    }

    /// Compiles this persona into a provider-neutral system instruction string.
    ///
    /// An empty persona produces a minimal neutral system instruction.
    pub fn compile(&self) -> String {
        let mut lines: Vec<String> = Vec::new();

        if let Some(name) = trimmed_non_empty(self.name.as_deref()) {
            lines.push(format!("You are {name}."));
        }
        if let Some(role) = trimmed_non_empty(self.role.as_deref()) {
            lines.push(format!("Role: {role}."));
        }
        if let Some(instructions) = trimmed_non_empty(self.instructions.as_deref()) {
            lines.push(instructions.to_string());
        }
        if let Some(tone) = trimmed_non_empty(self.behaviour.tone.as_deref()) {
            lines.push(format!("Tone: {tone}."));
        }
        if let Some(verbosity) = self.behaviour.verbosity {
            lines.push(verbosity.as_instruction().to_string());
        }
        if let Some(formality) = trimmed_non_empty(self.behaviour.formality.as_deref()) {
            lines.push(format!("Formality: {formality}."));
        }
        let constraints: Vec<&str> = self
            .behaviour
            .constraints
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if !constraints.is_empty() {
            lines.push("Constraints:".to_string());
            for constraint in constraints {
                lines.push(format!("- {constraint}"));
            }
        }

        if lines.is_empty() {
            "You are a helpful AI assistant.".to_string()
        } else {
            lines.join("\n")
        }
    }

    /// Compiles this persona into a system [`Message`] ready for context assembly.
    pub fn compile_message(&self) -> Message {
        Message::system(self.compile())
    }
}

fn trimmed_non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|s| !s.is_empty())
}

fn validate_optional_text(
    field: &'static str,
    value: Option<&str>,
    max_len: usize,
) -> Result<(), ValidationError> {
    if let Some(text) = value {
        if text.trim().is_empty() {
            return Err(ValidationError::new(field, "must not be blank"));
        }
        if text.len() > max_len {
            return Err(ValidationError::new(
                field,
                format!("must be at most {max_len} characters"),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::Role;

    #[test]
    fn compiles_structured_instructions() {
        let persona = Persona {
            name: Some("MathTutor".into()),
            role: Some("educator".into()),
            instructions: Some("You are a mathematics tutor.".into()),
            behaviour: Behaviour {
                tone: Some("patient".into()),
                verbosity: Some(Verbosity::Concise),
                formality: Some("friendly".into()),
                constraints: vec!["Show each step.".into()],
            },
        };
        assert!(persona.validate().is_ok());
        let compiled = persona.compile();
        assert!(compiled.contains("You are MathTutor."));
        assert!(compiled.contains("Role: educator."));
        assert!(compiled.contains("You are a mathematics tutor."));
        assert!(compiled.contains("Tone: patient."));
        assert!(compiled.contains("Keep responses concise."));
        assert!(compiled.contains("Formality: friendly."));
        assert!(compiled.contains("- Show each step."));
        assert_eq!(persona.compile_message().role, Role::System);
    }

    #[test]
    fn empty_persona_produces_neutral_instruction() {
        assert_eq!(
            Persona::default().compile(),
            "You are a helpful AI assistant."
        );
    }

    #[test]
    fn validation_rejects_blank_and_oversized_fields() {
        let blank = Persona {
            name: Some("   ".into()),
            ..Persona::default()
        };
        assert_eq!(blank.validate().unwrap_err().field, "persona.name");

        let long = Persona {
            instructions: Some("x".repeat(8_001)),
            ..Persona::default()
        };
        assert_eq!(long.validate().unwrap_err().field, "persona.instructions");

        let too_many = Persona {
            behaviour: Behaviour {
                constraints: vec!["rule".into(); 17],
                ..Behaviour::default()
            },
            ..Persona::default()
        };
        assert!(too_many.validate().is_err());
    }

    #[test]
    fn serde_roundtrip() {
        let persona = Persona {
            name: Some("Ada".into()),
            ..Persona::default()
        };
        let json = serde_json::to_string(&persona).unwrap();
        assert_eq!(serde_json::from_str::<Persona>(&json).unwrap(), persona);
    }
}
