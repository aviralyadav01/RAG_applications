"""
Sample Python program demonstrating functions and classes.
A simple Library Management System.
"""

from datetime import date


# ---------- Classes ----------

class Book:
    """Represents a single book in the library."""

    def __init__(self, title, author, isbn):
        self.title = title
        self.author = author
        self.isbn = isbn
        self.is_borrowed = False
        self.borrowed_by = None
        self.due_date = None

    def __str__(self):
        status = "Borrowed" if self.is_borrowed else "Available"
        return f"'{self.title}' by {self.author} [{status}]"


class Member:
    """Represents a library member."""

    def __init__(self, name, member_id):
        self.name = name
        self.member_id = member_id
        self.borrowed_books = []

    def borrow(self, book):
        self.borrowed_books.append(book)

    def return_book(self, book):
        if book in self.borrowed_books:
            self.borrowed_books.remove(book)

    def __str__(self):
        return f"Member: {self.name} (ID: {self.member_id})"


class Library:
    """Manages books, members, and borrowing operations."""

    def __init__(self, name):
        self.name = name
        self.books = []
        self.members = []

    def add_book(self, book):
        self.books.append(book)

    def register_member(self, member):
        self.members.append(member)

    def find_book_by_title(self, title):
        for book in self.books:
            if book.title.lower() == title.lower():
                return book
        return None

    def lend_book(self, title, member, due_date):
        book = self.find_book_by_title(title)
        if book is None:
            print(f"No book titled '{title}' found.")
            return False
        if book.is_borrowed:
            print(f"'{title}' is already borrowed.")
            return False

        book.is_borrowed = True
        book.borrowed_by = member
        book.due_date = due_date
        member.borrow(book)
        print(f"'{title}' lent to {member.name}, due {due_date}.")
        return True

    def return_book(self, title):
        book = self.find_book_by_title(title)
        if book is None or not book.is_borrowed:
            print(f"'{title}' was not borrowed.")
            return False

        member = book.borrowed_by
        book.is_borrowed = False
        book.borrowed_by = None
        book.due_date = None
        member.return_book(book)
        print(f"'{title}' returned by {member.name}.")
        return True

    def list_available_books(self):
        return [book for book in self.books if not book.is_borrowed]


# ---------- Standalone functions ----------

def print_catalog(library):
    """Prints every book in the library along with its status."""
    print(f"\nCatalog for {library.name}:")
    for book in library.books:
        print(f"  - {book}")


def days_until_due(due_date):
    """Returns the number of days remaining until a due date."""
    return (due_date - date.today()).days


# ---------- Demo / main ----------

def main():
    library = Library("City Public Library")

    # Add books
    library.add_book(Book("Dune", "Frank Herbert", "111"))
    library.add_book(Book("1984", "George Orwell", "222"))
    library.add_book(Book("The Hobbit", "J.R.R. Tolkien", "333"))

    # Register a member
    alice = Member("Alice", "M001")
    library.register_member(alice)

    print_catalog(library)

    due = date(2026, 10, 15)
    library.lend_book("1984", alice, due)

    print_catalog(library)

    print(f"\nDays until '1984' is due: {days_until_due(due)}")

    library.return_book("1984")
    print_catalog(library)


if __name__ == "__main__":
    main()