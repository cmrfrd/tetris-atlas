import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Return.bend as Return
import ../Tetris/ReturnBank.bend as Bank

def start() -> Game.State:
  Game.State{Game.empty(), 1}

def target() -> Game.State:
  Game.State{Game.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 0}

def reply_tree() -> Return.ReturnTree:
  +o : Return.ReturnEdge = Return.ReturnEdge{Policy.AtlasMove{Game.R0{}, 0n}, target(), Return.Finish{}}
  Return.Respond{o, o, o, o, o, o, o}

def rows() -> +List<Bank.Row>:
  [Bank.Row{start(), reply_tree()}]

law return_bank_accepts_live_local_tree:
  {Bank.check(rows(), Return.Atlas{[target()]}) == True{} : Bool}
def return_bank_accepts_live_local_tree():
  {==}

law return_bank_restarts_after_finish:
  {Bank.advance(Bank.ready(rows(), Return.Finish{}, start()), start(), Game.O{}) ==
    Bank.Continue{target(), Return.Finish{}} : Bank.Step}
def return_bank_restarts_after_finish():
  {==}

law return_bank_rejects_missing_destination:
  {Bank.closed(rows()) == False{} : Bool}
def return_bank_rejects_missing_destination():
  {==}

law return_bank_rejects_zero_move_cycle:
  {Bank.closed([Bank.Row{start(), Return.Finish{}}]) == False{} : Bool}
def return_bank_rejects_zero_move_cycle():
  {==}
