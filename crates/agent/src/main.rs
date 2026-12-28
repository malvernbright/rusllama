mod modes;
mod integrations;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "agent")]
#[command(about = "Standalone coding agent CLI", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start agent in project mode
    Project {
        #[arg(short, long)]
        path: Option<String>,
    },
    /// Start agent in individual chat mode
    Chat,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Project { path } => {
            modes::project_mode(path).await?;
        }
        Commands::Chat => {
            modes::chat_mode().await?;
        }
    }
    Ok(())
}
