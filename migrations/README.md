# Migrations

Alembic changes the database schema step by step, so an existing database gets every change that a new one has.
The app applies pending migrations when it starts, unless `DB_AUTO_MIGRATE=false`.

This page is for changing the schema. [Deployment](../docs/DEPLOYMENT.md#database-migrations) covers running migrations,
going back, and databases from before migrations existed.

## Adding a migration

Use a throwaway database: set `DATABASE_URL` first.

1. Change the tables in `backend/core/models.py`.
2. Create the migration:

   ```bash
   alembic revision --autogenerate -m "add tags to documents"
   ```

3. Read and correct the file. Alembic sees a rename as a removal and an addition, which loses the data, and it cannot know
   which values existing rows need.
4. Apply it, and check that it produces what the models describe:

   ```bash
   alembic upgrade head && alembic check
   ```

CI runs `alembic check` too, so a model change without its migration fails there.

## Good to know

- `alembic downgrade` can delete data. Below `0001_baseline` it deletes every table.
- `render_as_batch` is on because SQLite cannot change a column. Alembic copies the table instead. It has no effect on
  PostgreSQL.
- Two migrations cannot run at once in one Python process. `backend/core/database.py` has a lock for that.
