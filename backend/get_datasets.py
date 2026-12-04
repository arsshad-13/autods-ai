import asyncio
from app.database import AsyncSessionLocal
from app.models.dataset import Dataset
from sqlalchemy import select

async def main():
    async with AsyncSessionLocal() as db:
        res = await db.execute(select(Dataset))
        for d in res.scalars():
            print(f'{d.uuid} {d.original_filename} {d.status}')

if __name__ == "__main__":
    asyncio.run(main())
