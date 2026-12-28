pub async fn project_mode(path: Option<String>) -> anyhow::Result<()> {
    println!("[agent] Project mode started. Path: {:?}", path);
    // TODO: Implement project mode logic
    Ok(())
}

pub async fn chat_mode() -> anyhow::Result<()> {
    println!("[agent] Individual chat mode started.");
    // TODO: Implement chat mode logic
    Ok(())
}
