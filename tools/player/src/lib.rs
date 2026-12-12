//! Browser worker bridge to the same GameRoy revision as gbf-emu.
#![forbid(unsafe_code)]

use gameroy::{
    gameboy::{GameBoy, cartridge::Cartridge},
    interpreter::Interpreter,
};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Console {
    gb: GameBoy,
    next_frame: u64,
}

#[wasm_bindgen]
impl Console {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: Vec<u8>) -> Result<Console, JsError> {
        if !(0x8000..=0x800000).contains(&bytes.len()) || !bytes.len().is_multiple_of(0x4000) {
            return Err(JsError::new(
                "Expected a Game Boy cartridge of 32 KiB to 8 MiB.",
            ));
        }
        let cart = Cartridge::new(bytes).map_err(|(error, _)| JsError::new(&error))?;
        let gb = GameBoy::new(None, cart);
        let next_frame = gb.clock_count;
        Ok(Self { gb, next_frame })
    }

    /// Carry any instruction overshoot into the next video frame.
    pub fn frame(&mut self, buttons: u8) {
        self.gb.joypad = !buttons;
        self.next_frame += 70224;
        while self.gb.clock_count < self.next_frame {
            Interpreter(&mut self.gb).interpret_op();
        }
        self.gb.update_all();
        // Silent player. Keep the APU's pending output bounded during turbo.
        drop(self.gb.sound.borrow_mut().get_output(self.gb.clock_count));
    }

    pub fn pixels(&self) -> Vec<u8> {
        self.gb.ppu.borrow().screen.packed().to_vec()
    }

    pub fn read(&self, address: u16) -> u8 {
        // A debugger read of the finished page must also work if a frame
        // ends during mode 3, when the CPU would read 0xff from VRAM.
        if (0x8000..0xa000).contains(&address) {
            return self.gb.ppu.borrow().vram[usize::from(address - 0x8000)];
        }
        self.gb.read(address)
    }
}
