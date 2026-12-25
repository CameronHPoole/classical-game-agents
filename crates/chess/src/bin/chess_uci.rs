use std::io;

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    chess::uci::run_uci_loop(stdin.lock(), stdout.lock())
}
